"""Profile persistent appends with zero to three changing synthetic H.264 displays."""
import argparse
import asyncio
import json
import secrets
from time import monotonic

from PIL import Image, ImageDraw

from transport.client import connect, connection_options, validate_connection
from .ws_bench import encode, encoder

SIZES = [(2560, 1662), (2560, 1440), (1440, 2560)]
GOAL = ("In this latency benchmark, click the blue square centered on display 1 once every turn. "
        "Repeat even if nothing changes. Continue until the test stops. "
        "Only output click 1 X Y with the center coordinates.")
FIELDS = ("turn", "context_before", "usage", "images_sent", "vision_mode", "vision_tokens",
          "vision_wait_ms", "vision_ready", "vision_publish_ms", "render_ms", "engine_first_token_ms",
          "engine_queued_to_token_ms", "ttft_ms", "first_action_ms", "elapsed_ms",
          "speculative_bytes", "vision_overlap_ms")


def cards(size, count):
    """Independent keyframes allow an identical heartbeat or a moving marker."""
    x, y = (side // 2 for side in size)
    base = Image.new("RGB", size, "#f2f6fb")
    ImageDraw.Draw(base).rectangle((x - 60, y - 60, x + 60, y + 60), fill="#2060ff")
    frames = []
    for i in range(count):
        image = base.copy()
        x = i * (size[0] - 60) // count
        ImageDraw.Draw(image).rectangle((x, 0, x + 50, 50), fill="#208040")
        _, packet = encode(encoder(size), image, 0)
        frames.append(packet)
    return frames


async def session(args, frames, client):
    displays = [dict(id=i, shotWidth=w, shotHeight=h) for i, (w, h) in enumerate(args.sizes, 1)]
    cursor = [1, *(side // 2 for side in args.sizes[0])]
    through = 0
    async with connect(args.url) as (link, _):
        async def video():
            seq = 0
            while True:
                stamp = monotonic()
                for i, series in enumerate(frames, 1):
                    link.push(dict(display=i, epoch=1, seq=seq + 1, captured=stamp, confirmed=stamp,
                                   through=through, held=[], pending=0, key=True, cursor=cursor),
                              series[seq % len(series)])
                seq += 1
                await asyncio.sleep(.04)

        async def controls():
            nonlocal through
            link.send(dict(op="start", epoch=1, task=secrets.token_hex(8), goal=GOAL, displays=displays,
                           execute=True, fixture=True, turns=args.turns + 1, plan=False, budget=12000,
                           timeout=120, vision=args.vision))
            while True:
                event = await asyncio.wait_for(link.messages.get(), 30)
                if event["op"] == "input":
                    through = event["id"]
                    now = monotonic()
                    link.send(dict(op="result", epoch=1, id=through, received=now, started=now, finished=now))
                elif event["op"] == "metrics":
                    row = event["metrics"]
                    data = {k: row.get(k) for k in FIELDS}
                    data.update(sizes=args.sizes, changing=args.changing, clients=args.clients, client=client)
                    print(json.dumps(data), flush=True)
                    if row["turn"] >= args.turns:
                        return
                elif event["op"] == "pause":
                    raise RuntimeError(f"Session ended early with status {event['status']}")

        await link.run(controls(), video())


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    connection_options(p)
    p.add_argument("--changing", type=int, choices=range(4), required=True)
    p.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                   help="override the first display size in pixels")
    p.add_argument("--clients", type=int, default=1)
    p.add_argument("--turns", type=int, default=20)
    args = p.parse_args()
    validate_connection(p, args)
    if args.turns < 1 or args.clients < 1:
        p.error("Specify a positive number of clients and turns")
    args.sizes = SIZES[:max(1, args.changing)]
    if args.size:
        if any(side < 128 or side % 2 for side in args.size):
            p.error("H.264 card dimensions must be even and at least 128 pixels")
        args.sizes[0] = tuple(args.size)
    frames = [cards(size, 48 if args.changing else 1) for size in args.sizes]
    await asyncio.gather(*(session(args, frames, i) for i in range(args.clients)))


if __name__ == "__main__":
    asyncio.run(main())
