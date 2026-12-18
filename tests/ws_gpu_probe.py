"""Check dual-display GPU inference over FREEDIVE_URL using only synthetic video."""
import asyncio
import re
import secrets
from time import monotonic

from PIL import Image

from transport.client import connect, options
from .ws_bench import encode, encoder

SIZES = {11: (800, 600), 22: (1080, 1920)}
TASK = ("Click the center of display 1 exactly once. Both backgrounds will change after a delay. "
        "After your one click, output just a period (.) each turn until both backgrounds have changed. "
        "Then report only the two new background colors in English, separated by a comma, "
        "in display order.")


def stream(size, before, after):
    """Keep the first IDR as the only independent frame, even at a scene cut."""
    codec = encoder(size)
    codec.gop_size = 1000
    codec.options = {**codec.options, "x264-params": "scenecut=0"}
    cards = [Image.new("RGB", size, color) for color in (before, after)]
    for card, x in zip(cards, (32, size[0] - 96)):
        card.paste("black", (x, 32, x + 64, 96))

    def packet(seq, changed):
        key, data = encode(codec, cards[changed], seq)
        if key != (seq == 1):
            raise RuntimeError(f"Unexpected keyframe flag at frame {seq}")
        return key, data

    return packet


def verify(rows, click, change_seq):
    if not rows or rows[0]["images_sent"] != 2 or click is None:
        raise RuntimeError("Missing the initial display pair or simulated click")
    observed = False
    previous = {}
    for row in rows:
        if row["vision_mode"] == "demand" and (row["speculative_bytes"] or row["vision_overlap_ms"]):
            raise RuntimeError("Demand mode performed speculative encoding")
        capture = row["capture"]
        if row["backend"] != "embedded" or capture.get("gpu_displays") != 2:
            raise RuntimeError(f"Turn {row['turn']} did not decode both displays on GPU")
        # Confirmations advance the frame number, but retain the capture timestamp.
        # Only a fresh context needs another copy of an identical live image.
        current = {d["display_id"]: d["captured"] for d in row["displays"]}
        if not row["context_before"]:
            previous = {}
        count = row["images_sent"]
        if count != sum(current[d] != previous.get(d) for d in SIZES):
            raise RuntimeError(f"Turn {row['turn']} sent the wrong number of changed images")
        previous = current
        groups = row.get("vision_devices", [])
        if not isinstance(groups, list) or len(groups) != count:
            raise RuntimeError("Expected one GPU group per submitted image")
        for group in groups:
            if (not isinstance(group, list) or not group
                    or any(type(device) is not int or device < 0 for device in group)
                    or len(set(group)) != len(group)):
                raise RuntimeError(f"Invalid encoder GPU group {group!r}")
        if not count:
            if (row["vision_path"] != "unchanged" or row.get("gpu_descriptor_bytes")
                    or row.get("gpu_embedding_bytes")):
                raise RuntimeError("Unchanged displays should have no GPU image payload")
            continue
        if (row["vision_path"] != "embed" or row.get("gpu_descriptor_bytes") != 40 * count
                or row.get("gpu_embedding_bytes", 0) <= 0):
            raise RuntimeError(f"Turn {row['turn']} did not use GPU embeddings for every image")
        frames = {d["display_id"]: d["frame"] for d in row["displays"]}
        if all(frames[d] >= change_seq and capture["through"][str(d)] >= click for d in SIZES):
            observed = True
    if not observed:
        raise RuntimeError("No post-click turn consumed both changed P-frames")


async def probe():
    args = options(["--fixture", "--task", TASK])
    targets = secrets.SystemRandom().sample(["blue", "yellow", "white"], 2)
    streams = {d: stream(size, old, new) for (d, size), old, new in
               zip(SIZES.items(), ["red", "green"], targets)}
    layout = [dict(id=d, shotWidth=w, shotHeight=h) for d, (w, h) in SIZES.items()]

    async def session(link):
        rows = []
        seq = through = 0
        click = change_seq = None
        captured = monotonic()

        def publish():
            nonlocal seq
            seq += 1
            for display in reversed(streams):
                key, data = streams[display](seq, click is not None)
                link.push(dict(display=display, epoch=1, seq=seq, captured=captured,
                               confirmed=monotonic(), through=through, held=[], pending=0,
                               key=key, cursor=[11, 400, 300]), data)

        # Several observation-only turns can fit in one network round trip.
        # The two post-click P-frames can also land on different turns.
        link.send(dict(op="start", epoch=1, task=secrets.token_hex(8), goal=TASK, displays=layout,
                       execute=True, fixture=True, turns=20, plan=False, budget=12000,
                       timeout=45, vision=args.vision))
        publish()
        while True:
            try:
                event = await asyncio.wait_for(link.messages.get(), 2)
            except TimeoutError:
                publish()  # Heartbeat while the cold encoder loads.
                continue
            if event["op"] == "input":
                line = event["line"]
                through = event["id"]
                now = monotonic()
                if event["display"] == 11 and line == "click 400 300" and click is None:
                    click, change_seq, captured = through, seq + 1, now
                elif not line.startswith("move "):
                    raise RuntimeError(f"Unexpected simulated input {line!r} on {event['display']}")
                link.send(dict(op="result", epoch=1, id=through, received=now, started=now, finished=now))
                publish()
            elif event["op"] == "metrics":
                row = event["metrics"]
                rows.append(row)
                print(f"Turn {row['turn']} · {row['vision_mode']} · {row.get('vision_path')} · "
                      f"{row['capture'].get('gpu_displays', 0)} GPU displays · "
                      f"encoders {row.get('vision_devices', [])} · "
                      f"{row.get('gpu_descriptor_bytes', 0)} descriptor bytes · "
                      f"{row.get('gpu_embedding_bytes', 0)} embedding bytes · TTFT {row.get('ttft_ms')} ms")
            elif event["op"] == "pause":
                print(event["message"])
                verify(rows, click, change_seq)
                colors = re.findall(r"\b(?:blue|yellow|white|red|green)\b", event["message"].lower())
                if event["status"] != "finished" or colors != targets:
                    raise RuntimeError(f"Expected new colors in display order {targets}")
                return

    async with connect(args.url) as (link, _):
        await link.run(session(link))
    print("Verified the initial keyframes and both changed P-frames through GPU inference.")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(probe(), 60))
