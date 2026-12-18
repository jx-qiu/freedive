"""Direct RGB observations, history, and optional diagnostic JPEGs."""
import asyncio
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from struct import pack
import tempfile
import threading
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from av import VideoFrame
from PIL import Image

from agent.loop import Agent
from agent.memory import Memory
from agent.trace import RunTrace
from agent.vision import RGB, THUMBNAIL_SIZE, Frame, Screen, View, _jpeg
from server.screen import Sample
from tests.test_loop import Model


def frame(seq, color):
    pixels = Image.new("RGB", (320, 200), color)
    thumbnail = pixels.resize(THUMBNAIL_SIZE).convert("L")
    return Frame(seq, pixels.size, pixels, thumbnail, 0, 0, b"", display_id=13)


class DirectViewTests(unittest.IsolatedAsyncioTestCase):
    def test_digest_uses_dimensions_and_pixels_and_stays_immutable(self):
        original = Image.new("RGB", (16, 8), "red")
        rgb = RGB(original)
        self.assertEqual(rgb.native.tobytes(), original.tobytes())
        self.assertEqual(rgb.digest, sha256(pack("!II", 16, 8) + original.tobytes()).hexdigest())
        self.assertEqual(rgb, RGB(original.copy()))
        self.assertNotEqual(rgb, RGB(Image.new("RGB", (8, 16), "red")))
        original.putpixel((0, 0), (0, 0, 0))
        self.assertNotEqual(rgb, RGB(original))
        rgb.image.putpixel((0, 0), (0, 0, 0))
        self.assertEqual(rgb.image.getpixel((0, 0)), (255, 0, 0))

    def test_direct_views_scale_crop_and_cache_without_compression(self):
        source = frame(1, "white")
        source.pixels.putpixel((128, 96), (3, 25, 207))
        with patch("agent.vision._jpeg", side_effect=AssertionError("Unexpected JPEG encode")):
            normal = View(source, budget=8)
            self.assertLess(normal.size[0], source.size[0])
            self.assertEqual(normal.image.size, normal.size)
            self.assertIs(View(source, budget=8).image, normal.image)
            detail = View(source, box=(128, 96, 200, 150))
            self.assertEqual(detail.point(0, 0), (128, 96))
            self.assertEqual(detail.image.image.getpixel((0, 0)), (3, 25, 207))
            self.assertIs(View(source, box=detail.box).image, detail.image)
            self.assertEqual(len(source.views), 2)

    async def test_fused_preview_defers_native_conversion_across_heartbeats(self):
        source = Image.new("RGB", (2048, 1280), "white")
        source.putpixel((1400, 1100), (3, 25, 207))
        video = VideoFrame.from_image(source)

        def convert(**kwargs):
            if not kwargs:
                sleep(.02)  # Allow a second inspection to overlap the first.
            return video.to_image(**kwargs)

        load = Mock(side_effect=convert)
        sample = Sample(dict(seq=1, captured=1, display=13),
                        SimpleNamespace(width=2048, height=1280, to_image=load), 1)
        first = sample.prepare(None)
        sample.meta.update(seq=2, confirmed=1.1)
        idle = sample.prepare(first)
        primary = View(first)
        self.assertLess(primary.size[0], source.width)
        self.assertEqual(primary.image.size, primary.size)
        self.assertIs(primary.image, View(idle).image)
        load.assert_called_once_with(width=primary.size[0], height=primary.size[1], interpolation="LANCZOS")
        a, b = await asyncio.gather(
            asyncio.to_thread(View, first, box=(1400, 1100, 1410, 1110)),
            asyncio.to_thread(View, idle, box=(1399, 1100, 1410, 1110)))
        self.assertEqual(load.call_count, 2)
        self.assertEqual(a.image.image.getpixel((0, 0)), (3, 25, 207))
        self.assertEqual(b.image.image.getpixel((1, 0)), (3, 25, 207))
        self.assertIs(View(idle).image, primary.image)

    async def test_loop_keeps_inspection_and_recall_raw(self):
        screen = Screen()
        screen.dry_run = False
        screen.current = frame(1, "white")

        def change():
            screen.current = frame(2, "black")

        model = Model(["inspect 1 10 20 80 50", change], ["recall 1"], ["done Verified"])
        with closing(Memory(":memory:", "rgb", "Test")) as memory:
            agent = Agent(screen, model, memory, max_turns=3, log=lambda _: None)
            with patch("agent.vision._jpeg", side_effect=AssertionError("Unexpected JPEG encode")):
                self.assertEqual(await agent.run(), "Verified")
        first, detail, recalled = [req[2] for req in model.requests]
        self.assertEqual([img.size for img in detail], [(320, 200), (80, 50)])
        self.assertIs(first[0], recalled[1])
        self.assertIs(detail[0], recalled[0])
        self.assertNotEqual(first[0], detail[0])
        for turn, images in zip(agent.metrics, (first, detail, recalled), strict=True):
            self.assertEqual(turn["jpeg_bytes"], 0)
            self.assertEqual(turn["rgb_bytes"], sum(img.nbytes for img in images))

    async def test_traces_encode_only_in_worker_and_link_unchanged_previews(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        trace = RunTrace(state, "session", "task")
        image = View(frame(1, "red")).image
        workers = []

        def encode(pixels):
            workers.append(threading.get_ident())
            return _jpeg(pixels)

        with patch("agent.vision._jpeg", encode):
            first = trace.start(dict(system="test", images=[image]), [image], None)
            await first.finish("ok")
            again = trace.start(dict(system=None, images=[None]), [image], first.path.name)
            await again.finish("ok")
        self.assertEqual(len(workers), 1)
        self.assertNotEqual(workers[0], threading.get_ident())
        first_jpeg = first.file.with_name(first.record["images"][0])
        self.assertTrue(first_jpeg.samefile(again.file.with_name(again.record["images"][0])))
        with Image.open(first_jpeg) as preview:
            self.assertEqual(preview.size, image.size)
            self.assertEqual(preview.format, "JPEG")
