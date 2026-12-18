"""Check H.264 framing, display isolation and WebSocket backpressure."""
import asyncio
from fractions import Fraction
import json
import unittest
from unittest.mock import Mock

import av

from transport.link import Link
from transport.media import Frames, pack, unpack


def sample(display=11, *, epoch=1, seq=1, key=True):
    return dict(display=display, epoch=epoch, seq=seq, key=key, captured=2_510_060 + seq / 30,
                held=["shift"], through=0, pending=0, cursor=[display, 42, 17])


def encode(values):
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height = 192, 128
    encoder.pix_fmt = "yuv420p"
    encoder.time_base = Fraction(1, 30)
    encoder.profile = "Baseline"
    encoder.options = {"tune": "zerolatency", "preset": "ultrafast"}
    for i, value in enumerate(values):
        frame = av.VideoFrame(encoder.width, encoder.height, encoder.pix_fmt)
        for plane, level in zip(frame.planes, (value, 128, 128)):
            plane.update(bytes([level]) * plane.buffer_size)
        frame.pts = i
        packet, = encoder.encode(frame)
        yield packet


class MediaTests(unittest.IsolatedAsyncioTestCase):
    def test_original_h264_and_metadata_round_trip(self):
        for seq, packet in enumerate(encode([32, 32, 98]), 1):
            meta = sample(seq=seq, key=packet.is_keyframe)
            if seq == 1:
                decoder = av.CodecContext.create("h264", "r")
                captured = meta["captured"]
            elif seq == 2:
                meta.update(captured=captured, confirmed=captured + .1, through=1)
            meta["extra"] = "\n" * 500
            header, data = unpack(pack(meta, bytes(packet)))
            self.assertEqual(header, meta)
            self.assertEqual(data, bytes(packet))
            frame, = decoder.decode(av.Packet(data))
            self.assertAlmostEqual(bytes(frame.planes[0])[0], 98 if seq == 3 else 32, delta=2)

    def test_invalid_metadata_and_missing_frame(self):
        invalid = [dict(sample(), **change) for change in (
            {"seq": "2"}, {"confirmed": 0}, {"held": None}, {"cursor": [1, 2]}, {"key": 0},
        )]
        for message in (b"", b"x\ny", pack(sample(), b""), pack({}, b"x"),
                        *(pack(meta, b"x") for meta in invalid)):
            with self.subTest(message=message), self.assertRaises(ValueError):
                unpack(message)

    def test_overflow_or_sequence_gap_requires_independent_picture(self):
        feed = Frames()
        feed.push(sample(), b"a")
        for seq in range(2, 10):
            feed.push(sample(seq=seq, key=False), b"b")
        self.assertTrue(feed.queue.empty())
        feed.push(sample(seq=10), b"c")
        self.assertEqual(feed.queue.get_nowait()[1], b"c")
        feed.push(sample(seq=12, key=False), b"d")
        self.assertTrue(feed.queue.empty())
        feed.push(sample(seq=13), b"e")
        self.assertEqual(feed.queue.get_nowait()[1], b"e")

    async def test_slow_socket_prioritizes_controls_and_rotates_displays(self):
        sent = []
        blocked = asyncio.Event()
        drain = asyncio.Event()
        done = asyncio.Event()

        async def binary(message):
            meta, data = unpack(message)
            sent.append((meta["display"], bytes(data)))
            blocked.set()
            await drain.wait()
            if len(sent) == 4:
                done.set()

        async def text(message):
            sent.append(json.loads(message)["op"])

        link = Link(Mock(closed=False, send_str=text, send_bytes=binary))
        link.push(sample(11), b"a")
        link.push(sample(22), b"b")
        link.push(sample(11, seq=2, key=False), b"c")
        writer = asyncio.create_task(link.write())
        try:
            await asyncio.wait_for(blocked.wait(), 1)
            link.send(dict(op="result"))
            drain.set()
            await asyncio.wait_for(done.wait(), 1)
            self.assertEqual(sent, [(11, b"a"), "result", (22, b"b"), (11, b"c")])
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
