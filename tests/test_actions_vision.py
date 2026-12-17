"""Pure command and image tests. All frames are generated in memory."""

import unittest
import weakref
from unittest.mock import patch
from io import BytesIO
from math import ceil

from PIL import Image

from agent.actions import Cursor, native_line, parse
from agent.vision import Frame, Keyframes, Screen, View, action_views, fit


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
        cls.views = (cls.view,)

    def test_full_image_coordinates_and_native_scaling(self):
        click = parse("click 1 85 105", self.views)
        self.assertEqual(click.point, (171, 211))
        self.assertEqual(native_line(click, .5, .5), "click 85 105")
        self.assertEqual(parse("move 1 255 127", self.views).point, (511, 255))
        scroll = parse("scroll 0 480", self.views, cursor=Cursor(0, (512, 256), (1, 1)))
        self.assertEqual(native_line(scroll), "scroll 1 1 0 480")
        self.assertEqual(native_line(parse("double 1 85 105", self.views)), "double 171 211")

    def test_commands_distinguish_displays_even_with_identical_pixels(self):
        secondary = View(Frame.decode(1, jpeg(), display_id=123), 128)
        self.assertEqual(secondary.size, (512, 256))
        for verb in ("click", "double", "move"):
            with self.subTest(verb=verb):
                display = parse(f"{verb} 1 85 105", (self.view, secondary))
                target = parse(f"{verb} 2 85 105", (self.view, secondary))
                self.assertEqual((display.display_id, target.display_id), (0, 123))
                self.assertEqual(native_line(display), f"{verb} 171 211")
                self.assertEqual(native_line(target), f"{verb} 85 105")
        self.assertEqual(parse("click 2 511 255", (self.view, secondary)).point, (511, 255))
        for line in ('click 1 "Save"', 'click 2 "Save"', "click 1 511 255", "click 2 512 255",
                     "inspect 2 511 255 1 2"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, (self.view, secondary))

    def test_secondary_inspection_preserves_the_source_and_crop_offset(self):
        secondary = View(Frame.decode(1, jpeg(), display_id=42), 32)
        region = parse("inspect 2 64 32 128 64", (self.view, secondary))
        self.assertEqual(region.display_id, 42)
        self.assertEqual(region.args, (128, 64, 384, 192))
        detail = View(secondary.frame, 8, region.args)
        click = parse("click 3 127 63", (self.view, secondary, detail))
        self.assertEqual(click.display_id, 42)
        self.assertEqual(native_line(click), "click 383 191")

    def test_pointer_gestures_use_the_selected_image_for_all_points(self):
        secondary = View(Frame.decode(1, jpeg(), display_id=27), 8, (128, 64, 384, 192))
        for line, wire in (
            ("right 1 3 5", "click 7 11 right"),
            ("hold 1 3 5 left 1", "hold mouse 7 11 left 1"),
            ("right 2 3 5", "click 135 75 right"),
            ("hold 2 3 5 right 5000", "hold mouse 135 75 right 5000"),
            ("drag 2 3 5 to 2 127 63", "drag 135 75 383 191"),
        ):
            with self.subTest(line=line):
                action = parse(line, (self.view, secondary))
                self.assertEqual(native_line(action), wire)
        drag = parse("drag 1 3 5 to 1 10 21", self.views)
        self.assertEqual((drag.point, drag.destination), ((7, 11), (21, 43)))
        self.assertEqual(native_line(drag, .5, .5), "drag 3 5 10 21")
        for line in ("drag 2 1 1 to 2 128 0", "drag 2 1 1 to 2 0 64", "drag 2 1 1 to 1 3 4",
                     "drag 2 1 1 to 2 32", "delta 2 5 5 -2049 0",
                     "hold 2 128 0 left 1", "hold 2 1 2 middle 1", "hold 2 1 2 left 5001"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, (self.view, secondary))

    def test_missing_or_invalid_image_never_falls_back_to_the_display(self):
        for action, args in (("click", "5 6"), ("double", "5 6"), ("move", "5 6"),
                             ("right", "5 6"), ("drag", "5 6 to 2 2 3"), ("hold", "5 6 right 100"),
                             ("inspect", "5 6 2 3")):
            for selector in ("", "0 ", "2 ", "3 ", "-1 "):
                line = f"{action} {selector}{args}"
                with self.subTest(line=line), self.assertRaises(ValueError):
                    parse(line, self.views)

    def test_cursor_round_trips_through_fractional_scaling(self):
        crop = View(Frame.decode(1, jpeg(), display_id=27), 8, (34, 21, 367, 219))
        width, height = crop.size
        for x in range(width):
            point = (x, x % height)
            cursor = Cursor(27, (512, 256), crop.point(*point))
            self.assertEqual(cursor.locate((self.view, crop))[2:], point)

    def test_cursor_uses_the_correct_display_and_current_crop(self):
        target = View(Frame.decode(1, jpeg(), display_id=27), 8, (128, 64, 384, 192))
        cursor = Cursor(27, (512, 256), (151, 75))
        self.assertEqual(cursor.locate((self.view, target))[2:], (11, 5))
        for line, wire in (
            ("down w", "hold w"), ("up w", "release w"),
            ("down mouse1", "hold mouse 151 75 left"),
            ("down mouse2", "hold mouse 151 75 right"),
            ("down mouse3", "hold mouse 151 75 middle"),
            ("up mouse1", "release mouse left"),
            ("delta -4 5", "delta 143 85 -8 10"),
            ("scroll 0 120", "scroll 151 75 0 120"),
        ):
            with self.subTest(line=line):
                self.assertEqual(native_line(parse(line, (self.view, target), cursor)), wire)
        for line in ("down mouse4", "down shift+w", "up a+b", "delta -2049 0",
                     "scroll 2 down", "delta 1 3 5 -4 5", "scroll 5"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, (self.view, target), cursor)
        for line in ("down mouse1", "delta 2 3", "scroll 0 -5"):
            with self.assertRaises(ValueError):
                parse(line, self.views, cursor=cursor)  # secondary disappeared
        self.assertEqual(native_line(parse("up mouse1", self.views)), "release mouse left")

    def test_text_and_shortcuts_round_trip(self):
        for line in ("open TextEdit", "open Google Chrome", "open 微信", "type hello", "press cmd+l",
                     "press cmd+s", "press shift+tab", "press ctrl+o", "press cmd+shift+g"):
            with self.subTest(line=line):
                cmd = parse(line, self.views)
                self.assertIsNone(cmd.point)
                self.assertEqual(native_line(cmd), line)

    def test_bare_key_aliases_keep_wire_format(self):
        for source, canonical in (
            ("press Cmd+L", "press cmd+l"),
            ("press Command+Q", "press cmd+q"),
            ("press Command+Tab", "press cmd+tab"),
            ("press Command+Space", "press cmd+space"),
            ("press Command+Backtick", "press cmd+backtick"),
            ("press Return", "press enter"),
            ("press Command+A", "press cmd+a"),
            ("press ESC", "press escape"),
            ("hold Control+Alt+Shift+K 350", "hold ctrl+option+shift+k 350"),
        ):
            with self.subTest(source=source):
                command = parse(source, self.views)
                self.assertEqual(command, parse(canonical, self.views))
                self.assertEqual(native_line(command), canonical)

    def test_keys_are_bare_and_each_alias_occurs_only_once(self):
        for line in (
            "hold return+enter 25", 'press "cmd+l"', 'press "enter"', 'hold "x" 300',
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, self.views)

    def test_keys_shortcuts_and_timed_chords(self):
        for key in (*"abcdefghijklmnopqrstuvwxyz0123456789", "f1", "f12", "space", "pageup",
                    "ctrl", "cmd", "shift", "option", "cmd+shift+z", "option+left", "cmd+["):
            with self.subTest(key=key):
                action = parse(f"press {key}", self.views)
                self.assertEqual(native_line(action), action.line)
        for key, ms in (("1", 15), ("shift", 1), ("left", 5000), ("ctrl+shift+k", 100), ("a+b+space", 320)):
            with self.subTest(key=key):
                action = parse(f"hold {key} {ms}", self.views)
                self.assertEqual(action.verb, "press")
                self.assertEqual(action.args, (key, ms))
                self.assertEqual(native_line(action), f"hold {key} {ms}")
        for line in ("hold a -1", "hold b 0", "hold c 5001", "hold a+a 30", "press a+b",
                     "hold a+b+c+d 100", "press f13", "press cmd+l 3000",
                     "press ctrl+ctrl+k", "press cmd++k"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, self.views)

    def test_open_accepts_a_single_app_name_only(self):
        for line in ("open", "open   ", 'open "Safari"', "open https://example.com",
                     "open mailto:test@example.org", "open ~/Desktop", "open /Applications",
                     "open System\nSettings", "open " + "x" * 201):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, self.views)

    def test_inspection_maps_edges_and_crop_relative_points(self):
        full = parse("inspect 1 0 0 256 128", self.views)
        self.assertEqual(full.args, (0, 0, 512, 256))
        region = parse("inspect 1 64 32 128 64", self.views)
        self.assertEqual(region.args, (128, 64, 384, 192))
        detail = View(self.view.frame, 8, region.args)
        self.assertEqual(detail.size, (128, 64))
        self.assertEqual(native_line(parse("click 2 0 0", (self.view, detail))), "click 129 65")
        self.assertEqual(parse("click 2 127 63", (self.view, detail)).point, (383, 191))
        self.assertEqual(parse("inspect 2 127 63 1 1", (self.view, detail)).args, (382, 190, 384, 192))
        with self.assertRaises(ValueError):
            parse("click 2 128 64", (self.view, detail))

    def test_wait_is_independent_of_target_and_image_scale(self):
        for ms in (1, 500, 10000):
            cmd = parse(f"wait {ms}", self.views)
            self.assertEqual(cmd.args, (ms,))
            self.assertIsNone(cmd.point)
            self.assertIsNone(cmd.display_id)
            self.assertEqual(native_line(cmd, 2, 3), f"wait {ms}")

    def test_literal_text_and_nonphysical_commands(self):
        typed = parse('type Search "Jev" 中文 🚀', self.views)
        self.assertEqual(typed.args, ('Search "Jev" 中文 🚀',))
        self.assertEqual(native_line(typed), typed.line)
        self.assertEqual(native_line(parse("press cmd+a", self.views)), "press cmd+a")
        for line, args in [
            (r"write notes a\nb", ("notes", r"a\nb")),
            ("append notes  c ", ("notes", " c ")),
            ("read notes", ("notes",)),
            ("note A fact", ("A fact",)),
            ("done Finished", ("Finished",)),
            ("history 30", (30,)),
            ("history 20 341", (20, 341)),
        ]:
            with self.subTest(line=line):
                action = parse(line, self.views)
                self.assertEqual(action.args, args)
                self.assertIsNone(action.point)
                with self.assertRaises(ValueError):
                    native_line(action)

    def test_type_preserves_everything_after_one_separator(self):
        for text in ('"hello"', 'print("hi")', r"\n\t\u0041", "  indented  ", " ", "#1", ":a", "x press enter"):
            with self.subTest(text=text):
                cmd = parse("type " + text, self.views)
                self.assertEqual(cmd.args, (text,))
                self.assertEqual(native_line(cmd), "type " + text)

    def test_history_bounds(self):
        for args in ("1", "10 1", "29", "30 999999999999999999"):
            self.assertEqual(parse(f"history {args}", self.views).args, tuple(map(int, args.split())))
        for args in ("0", "31", "1 0", "1 1000000000000000000"):
            with self.assertRaises(ValueError):
                parse(f"history {args}", self.views)

    def test_rejection_explains_the_format_without_copying_free_text(self):
        for line, error in [
            ("press cmd+f16", "Unsupported key"),
            ('press "private text"', "Remove quotes around key names"),
            ('launch "private text"', "Unknown action launch"),
            ("drag 4 5 6 7", "Select an image number"),
            ("```private text", "Markdown"),
            ("I will enter private text.", "Expected a command line"),
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError) as caught:
                parse(line, self.views)
            self.assertIn(error, str(caught.exception))
            self.assertNotIn("private text", str(caught.exception))

    def test_invalid_arguments_or_actions_are_refused(self):
        for line in [
            "", "click 1", "click 1 1.5 2", "click 1 4 4 4", "click 1 -1 0", "click 1 0 128",
            "move 1 256 0", "double 1 256 0", "inspect 1 1 1 0 4", "inspect 1 0 0 2 -1",
            "inspect 1 255 127 2 1", "inspect 1 0 -1 1 1", "history 0", "history 31",
            "history 1 0", "history 1 1 1", "history -1 10",
            'search "Maya"', "follow 1", "seen A fact", "seen: A fact",
            "observe", "EOS", "timer 0", "timer 500", "wait", "wait -1", "wait 0",
            "wait 0.5", "wait 1 2", "wait 10001", "shell whoami", "write missing",
            "type", "type ", "append  data", "read two words", "type a\nb", "note ", "done", "stop",
            "note \x00", "type " + "x" * 2001, "click 1 0 0\npress enter",
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, self.views)


class VisionTests(unittest.TestCase):
    def test_each_display_keeps_its_full_budget_and_image_order(self):
        frames = tuple(Frame.decode(1, jpeg(size), display_id=i)
                       for size, i in [((2560, 1663), 45), ((1440, 2560), 7), ((2560, 1440), 838)])
        expected = [(1536, 998), (928, 1650), (1650, 928)]
        for count in (1, 2, 3):
            views = action_views(frames[:count])
            self.assertEqual([v.size for v in views], expected[:count])
            for index, view in enumerate(views, 1):
                with self.subTest(count=count, index=index):
                    with Image.open(BytesIO(view.jpeg)) as image:
                        self.assertEqual(image.size, view.size)
                    x, y = (dimension // 2 for dimension in view.size)
                    cmd = parse(f"click {index} {x} {y}", views)
                    self.assertEqual(cmd.display_id, frames[index - 1].display_id)
                    self.assertEqual(cmd.point, view.point(x, y))

    def test_inspection_uses_original_samples_on_the_source_display(self):
        # A one-pixel stripe would disappear if the crop came from the normal view.
        source = jpeg((1024, 512), patch=(256, 128, 257, 256))
        frame = Frame.decode(2, source, display_id=22)
        normal = View(frame, 128)
        self.assertEqual(normal.size, (512, 256))
        region = parse("inspect 1 128 64 128 64", (normal,))
        detail = View(frame, 2048, region.args)
        self.assertEqual(detail.size, (256, 128))
        with Image.open(BytesIO(detail.jpeg)) as image:
            self.assertLess(image.getpixel((0, 20))[0], 32)
            self.assertGreater(image.getpixel((1, 20))[0], 220)
        self.assertEqual(detail.point(255, 127), (511, 255))
        self.assertEqual(detail.crop(0, 0, 64, 64), (256, 128, 320, 192))

    def test_history_keeps_only_four_departed_views_per_instruction(self):
        history = Keyframes()
        view = View(Frame.decode(1, jpeg()))
        history.observe(1, (view,))
        history.observe(2, (view,))
        self.assertFalse(history.describe())
        for turn in range(3, 9):
            data = jpeg(patch=(0, 0, 256, 256)) if turn % 2 else jpeg()
            history.observe(turn, (View(Frame.decode(turn, data)),))
        self.assertEqual([item.turn for item in history.frames], [4, 5, 6, 7])
        self.assertEqual(history.get(6).jpeg, view.jpeg)
        with self.assertRaises(ValueError):
            history.get(3)
        self.assertFalse(Keyframes().describe())

    def test_full_and_inspected_views_budget_pixels(self):
        screen = Screen()
        screen.push(1, jpeg((1600, 1024), patch=(100, 100, 200, 200)))
        frame = screen.current
        normal = View(frame)
        hd = View(frame, 2048, (0, 0, 1600, 1024))
        crop = View(frame, 2048, (100, 100, 200, 200))
        self.assertLess(normal.size[0], hd.size[0])
        self.assertEqual(hd.size, (1600, 1024))
        self.assertEqual(crop.size, (100, 100))
        for view, budget in [(normal, 1536), (hd, 2048), (crop, 2048)]:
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

    def test_grid_depends_only_on_target_and_dimensions(self):
        source = jpeg()
        before = Frame.decode(7, source, display_id=12)
        other = Frame.decode(7, source, display_id=13)
        resized = Frame.decode(8, jpeg((511, 256)), display_id=12)
        changed = Frame.decode(9, jpeg(patch=(0, 0, 256, 256)), display_id=12)
        self.assertFalse(before.same_grid(other))
        self.assertFalse(before.same_grid(resized))
        self.assertTrue(before.same_grid(changed))
        history = Keyframes()
        history.observe(1, action_views([before]))
        self.assertTrue(history.observe(2, action_views([changed])))

    def test_identical_heartbeat_keeps_fresh_timing_and_reuses_views(self):
        screen = Screen()
        data = jpeg((1600, 1024))
        screen.push(1, data, captured=1.0)
        first = screen.current
        normal = View(first)
        region = (40, 40, 140, 130)
        detail = View(first, 2048, region)
        with patch.object(Image, "open", side_effect=AssertionError("decoded twice")):
            screen.push(2, bytes(bytearray(data)), captured=2.0)
        second = screen.current
        self.assertIsNot(first, second)
        self.assertEqual((first.seq, first.captured), (1, 1.0))
        self.assertEqual((second.seq, second.captured), (2, 2.0))
        self.assertIs(View(second).jpeg, normal.jpeg)
        self.assertIs(View(second, 2048, region).jpeg, detail.jpeg)
        self.assertIs(View(second, 2048).jpeg, first.source)
        self.assertIsNot(View(second, 2048, (0, 0, 100, 90)).jpeg, detail.jpeg)
        self.assertEqual(len(second.views), 2)

    def test_tiny_change_invalidates_cached_jpeg_even_if_thumbnail_is_similar(self):
        screen = Screen()
        screen.push(1, jpeg((1600, 1024)))
        first = screen.current
        old = View(first)
        screen.push(2, jpeg((1600, 1024), patch=(10, 10, 25, 25)))
        history = Keyframes()
        history.observe(1, action_views([first]))
        self.assertFalse(history.observe(2, action_views([screen.current])))
        self.assertNotEqual(old.jpeg, View(screen.current).jpeg)

    def test_non_jpeg_frames_are_refused(self):
        screen = Screen()
        buf = BytesIO()
        Image.new("L", (16, 16)).save(buf, format="PNG")
        with self.assertRaises(ValueError):
            screen.push(1, buf.getvalue())
        self.assertIsNone(screen.current)

    def test_sequence_numbers_are_local_to_each_display(self):
        screen = Screen()
        screen.push(450, jpeg(), display_id=79)
        screen.push(2, jpeg((64, 128)), display_id=2)
        screen.push(1, jpeg((128, 64)), display_id=2)
        self.assertEqual(screen.current.display_id, 79)
        self.assertEqual(screen.frames[2].pixels.size, (64, 128))
        self.assertEqual(tuple(screen.frames), (79, 2))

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
