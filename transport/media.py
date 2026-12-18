"""Each binary message is a JSON metadata line and one Annex B H.264 access unit."""
import asyncio
import json


def pack(meta, data):
    return json.dumps(meta, separators=(",", ":"), allow_nan=False).encode() + b"\n" + data


def unpack(message):
    end = message.find(b"\n", 0, 65536)
    if end <= 0 or end + 1 == len(message):
        raise ValueError("Expected metadata and an H.264 frame")
    meta = json.loads(message[:end])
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
    if type(meta.get("key")) is not bool:
        raise ValueError("Invalid keyframe flag")
    return meta, memoryview(message)[end + 1:]


class Frames:
    """Bound the backlog for one display. Resume at a keyframe after any gap."""

    def __init__(self):
        self.queue = asyncio.Queue(maxsize=3)
        self.next_seq = None

    def push(self, meta, data):
        if self.queue.full() or meta["seq"] != self.next_seq:
            while not self.queue.empty():
                self.queue.get_nowait()
            self.next_seq = None
        if self.next_seq is None and not meta["key"]:
            return
        self.next_seq = meta["seq"] + 1
        self.queue.put_nowait((meta, data))
