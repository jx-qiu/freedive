"""One pre-encoded H.264 WebRTC track per display, with frame-local metadata."""

import asyncio
import json

from aiortc import MediaStreamTrack, RTCPeerConnection, RTCRtpSender
from aiortc.jitterbuffer import JitterBuffer
from aiortc.mediastreams import MediaStreamError, VIDEO_CLOCK_RATE, VIDEO_TIME_BASE
import av
from av.sidedata.sidedata import Type


_UUID = bytes.fromhex("ddc2c5b95e5e4de6b2669a74d85755ac")


def prepare_receivers(pc: RTCPeerConnection):
    """Allow a whole desktop keyframe to arrive before releasing its packets."""
    for transceiver in pc.getTransceivers():
        if transceiver.kind == "video":
            # aiortc 1.17.2 has no public capacity knob. Its 512 packets can
            # truncate even the initial IDR of a 2560x1600 text window. This
            # only changes capacity, not playout delay or frame prefetch.
            transceiver.receiver._RTCRtpReceiver__jitter_buffer = JitterBuffer(
                capacity=4096, is_video=True)


def _sei(meta: dict) -> bytes:
    # Annex B SEI NAL (6), user_data_unregistered (5), size, UUID, JSON,
    # rbsp_trailing_bits. The UUID and ASCII JSON contain no zero bytes, so
    # the payload cannot form a start code or require emulation prevention.
    data = _UUID + json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("ascii")
    blocks, tail = divmod(len(data), 255)
    return b"\x00\x00\x00\x01\x06\x05" + b"\xff" * blocks + bytes([tail]) + data + b"\x80"


def decode_meta(frame: av.VideoFrame) -> dict:
    # A codec may supply its own unregistered SEI. Slicing preserves all
    # entries of the same type, whereas the PyAV mapping keeps only one.
    items = (bytes(item) for item in frame.side_data[:] if item.type == Type.SEI_UNREGISTERED)
    payloads = [data[len(_UUID):] for data in items if data.startswith(_UUID)]
    if len(payloads) != 1:
        raise ValueError("Expected one display metadata record per frame")
    meta = json.loads(payloads[0])
    if not isinstance(meta, dict):
        raise ValueError("Invalid display metadata")
    for name in ("epoch", "display", "seq", "through", "pending"):
        if type(meta.get(name)) is not int or meta[name] < 0:
            raise ValueError(f"Invalid display {name}")
    captured = meta.get("captured")
    confirmed = meta.get("confirmed", captured)
    if (type(captured) not in (float, int) or type(confirmed) not in (float, int)
            or not 0 <= captured <= confirmed < float("inf")):
        raise ValueError("Invalid display timestamps")
    held = meta.get("held")
    if not isinstance(held, list) or not all(isinstance(key, str) for key in held):
        raise ValueError("Invalid held inputs")
    cursor = meta.get("cursor")
    if cursor is not None and (not isinstance(cursor, list) or len(cursor) != 3
                               or any(type(v) is not int for v in cursor)):
        raise ValueError("Invalid cursor sample")
    return meta


class VideoTrack(MediaStreamTrack):
    """Feed aiortc packets for RTP fragmentation, without re-encoding pixels."""

    kind = "video"

    def __init__(self):
        super().__init__()
        self._frames = asyncio.Queue(maxsize=3)
        self._epoch = -1
        self._next_seq = None
        self._pts = -1

    def clear(self):
        """Discard queued frames and wait for an independent picture."""
        while not self._frames.empty():
            self._frames.get_nowait()
        self._next_seq = None

    def push(self, meta: dict, data: bytes):
        epoch, seq = meta["epoch"], meta["seq"]
        if self.readyState != "live" or epoch < self._epoch:
            return
        # P-frames can depend on every previous access unit back to the IDR.
        if epoch != self._epoch or seq != self._next_seq or self._frames.full():
            self.clear()
            self._epoch = epoch
        if self._next_seq is None and not meta["key"]:
            return
        self._next_seq = seq + 1
        sample = meta.get("confirmed", meta["captured"])
        self._pts = max(self._pts + 1, round(sample * VIDEO_CLOCK_RATE))
        packet = av.Packet(_sei(meta) + data)
        packet.time_base = VIDEO_TIME_BASE
        packet.pts = self._pts
        self._frames.put_nowait(packet)

    async def recv(self) -> av.Packet:
        if self.readyState != "live":
            raise MediaStreamError
        packet = await self._frames.get()
        if packet is None:
            raise MediaStreamError
        return packet

    def stop(self):
        super().stop()
        self.clear()
        self._frames.put_nowait(None)


def add_video(pc: RTCPeerConnection, track: VideoTrack):
    """Offer only H.264 and its associated retransmission payload types."""
    transceiver = pc.addTransceiver(track, direction="sendonly")
    codecs = RTCRtpSender.getCapabilities("video").codecs
    transceiver.setCodecPreferences([c for c in codecs if c.mimeType in ("video/H264", "video/rtx")])
