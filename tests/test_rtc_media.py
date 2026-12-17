"""Synthetic video through the same H.264 packetizer, SRTP and decoder as live."""
import asyncio
from fractions import Fraction
import unittest

from aiortc import RTCBundlePolicy, RTCConfiguration, RTCPeerConnection
from aiortc.mediastreams import MediaStreamError
from aiortc.rtp import RtpPacket
import av

from rtc.media import VideoTrack, _sei, add_video, decode_meta, prepare_receivers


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
    async def test_high_detail_desktop_keyframe_fits_without_packet_loss(self):
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(pc.close)
        receiver = pc.addTransceiver("video", direction="recvonly").receiver
        prepare_receivers(pc)
        # A dense text display can take over 900 RTP packets for the first IDR.
        for i in range(930):
            packet = RtpPacket(sequence_number=i, timestamp=9000, marker=int(i == 929))
            packet._data = b"pixels"
            lost, images = receiver._RTCRtpReceiver__jitter_buffer.add(packet)
            self.assertFalse(lost)
        self.assertEqual([frame.data for frame in images], [b"pixels" * 930])

    def test_missing_malformed_and_ambiguous_frame_metadata(self):
        packet, = encode([50])
        sei = _sei(sample())
        invalid = [dict(sample(), **change) for change in (
            {"seq": "2"}, {"confirmed": 0}, {"held": None}, {"cursor": [1, 2]},
        )]
        for prefix in (b"", _sei({"epoch": 2}), sei + sei, sei.replace(b'"seq":1', b'"seq"/1'),
                       *map(_sei, invalid)):
            with self.subTest(length=len(prefix)):
                # libx264 attaches its own user_data_unregistered item to an IDR.
                frame, = av.CodecContext.create("h264", "r").decode(av.Packet(prefix + bytes(packet)))
                with self.assertRaises(ValueError):
                    decode_meta(frame)

    async def test_buffer_skips_dependent_frames_until_next_keyframe(self):
        track = VideoTrack()
        track.push(sample(), b"a")
        for seq in range(2, 10):
            track.push(sample(seq=seq, key=False), b"b")
        track.push(sample(seq=10), b"c")
        self.assertTrue(bytes(await track.recv()).endswith(b"c"))
        track.push(sample(seq=12, key=False), b"d")
        track.push(sample(seq=13), b"e")
        self.assertTrue(bytes(await track.recv()).endswith(b"e"))

    async def test_new_epoch_discards_queued_packets_and_needs_a_keyframe(self):
        track = VideoTrack()
        track.push(sample(), b"a")
        track.push(sample(epoch=2, key=False), b"b")
        track.push(sample(seq=2), b"old")
        track.push(sample(epoch=2, seq=2), b"c")
        self.assertTrue(bytes(await track.recv()).endswith(b"c"))
        pending = asyncio.create_task(track.recv())
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        track.stop()
        with self.assertRaises(MediaStreamError):
            await asyncio.wait_for(pending, 1)

    async def test_idle_samples_keep_original_capture_time_but_advance_rtp(self):
        track = VideoTrack()
        meta = sample()
        for packet in encode([32, 32]):
            track.push(meta, bytes(packet))
            meta.update(seq=2, key=False, confirmed=meta["captured"] + .1, through=1)
        first, idle = await track.recv(), await track.recv()
        self.assertEqual(idle.pts - first.pts, 9000)
        decoder = av.CodecContext.create("h264", "r")
        self.assertEqual(decode_meta(decoder.decode(first)[0]), sample())
        self.assertEqual(decode_meta(decoder.decode(idle)[0]), meta)

    async def test_webrtc_pairs_metadata_and_pixels_across_displays(self):
        config = RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE)
        mac, server = RTCPeerConnection(config), RTCPeerConnection(config)
        self.addAsyncCleanup(mac.close)
        self.addAsyncCleanup(server.close)
        incoming = []
        server.on("track", incoming.append)
        tracks = {11: VideoTrack(), 22: VideoTrack()}
        for track in tracks.values():
            add_video(mac, track)
        await mac.setLocalDescription(await mac.createOffer())
        self.assertIn("H264/90000", mac.localDescription.sdp)
        self.assertNotIn("VP8", mac.localDescription.sdp)
        await server.setRemoteDescription(mac.localDescription)
        await server.setLocalDescription(await server.createAnswer())
        await mac.setRemoteDescription(server.localDescription)
        self.assertEqual(len(incoming), 2)

        expected = {}
        for display, track in tracks.items():
            values = [display * 3, display * 6, display * 9]
            for seq, (packet, y) in enumerate(zip(encode(values), values), 1):
                meta = sample(display, seq=seq, key=packet.is_keyframe)
                if seq == 2:
                    # Exercise size extensions in the SEI and fragmented payloads.
                    meta["extra"] = "test" * 500
                expected[display, seq] = (meta, y)
                track.push(meta, bytes(packet))
        async with asyncio.timeout(5):
            for remote in incoming:
                for seq in range(1, 4):
                    frame = await remote.recv()
                    meta = decode_meta(frame)
                    original, y = expected.pop((meta["display"], seq))
                    self.assertEqual(meta, original)
                    self.assertAlmostEqual(bytes(frame.planes[0])[0], y, delta=2)
        self.assertFalse(expected)
