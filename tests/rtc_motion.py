"""One changing synthetic H.264 screen. All inputs terminate in this process."""
import asyncio
from contextlib import aclosing
import secrets
from time import monotonic

import aiohttp
from PIL import Image

from rtc.client import options
from rtc.link import Link
from rtc.media import VideoTrack, add_video
from .rtc_bench import encode, encoder

TASK = ("This test card changes color once when clicked. Click its center exactly once. "
        "In that same batch, immediately after the click on a new command line, store a note "
        "listing every integer from 1 through 180 separated by commas, without omissions. "
        "Then observe the changed card and report its new color in English.")


def keyframe(color):
    image = Image.new("RGB", (800, 600), color)
    _, data = encode(encoder(image.size), image, 0)
    return data


async def probe():
    args = options(["--fixture", "--task", TASK])
    token = args.token_file.read_text().strip()
    target = secrets.choice(["blue", "yellow"])
    cards = [keyframe("red"), keyframe(target)]
    track = VideoTrack()
    changed, through = False, 0
    captured = monotonic()
    metrics = []

    async def video():
        seq = 0
        while True:
            seq += 1
            track.push(dict(display=11, epoch=1, seq=seq, captured=captured, confirmed=monotonic(),
                            through=through, held=[], pending=0, key=True, cursor=[11, 400, 300]),
                       cards[int(changed)])
            await asyncio.sleep(.05)

    async def controls(link):
        nonlocal changed, captured, through
        link.send(dict(op="start", epoch=1, task=secrets.token_hex(8), goal=TASK,
                       displays=[dict(id=11, track=track.id, shotWidth=800, shotHeight=600)],
                       execute=True, fixture=True, turns=6, plan=False, budget=12000,
                       timeout=30, vision=args.vision))
        while True:
            event = await link.read()
            if event["op"] == "input":
                line = event["line"]
                if line == "click 400 300" and not changed:
                    changed = True
                elif not line.startswith("move "):
                    raise RuntimeError(f"Unexpected simulated command {line!r}")
                through = event["id"]
                now = monotonic()
                link.send(dict(op="result", epoch=1, id=through, received=now, started=now, finished=now))
                captured = monotonic()
            elif event["op"] == "metrics":
                row = event["metrics"]
                metrics.append(row)
                print(f"Turn {row['turn']} · {row.get('vision_path')} · "
                      f"overlap {row.get('vision_overlap_ms', 0)} ms · TTFT {row.get('ttft_ms')} ms")
            elif event["op"] == "pause":
                result = event["message"]
                print(result)
                if not changed or not result.startswith("Finished") or target not in result.lower():
                    raise RuntimeError("The model did not verify the changed card")
                break

    async with aiohttp.ClientSession() as client, client.ws_connect(
            args.url, headers={"Authorization": "Bearer " + token}) as ws:
        config = await ws.receive_json()
        async with aclosing(Link(config["relay"])) as link:
            add_video(link.pc, track)
            await link.signal(ws, offer=True)
            await link.opened.wait()
            await link.run(ws, video(), controls(link))
    if not metrics or any(m["backend"] != "embedded" for m in metrics):
        raise RuntimeError("Expected the embedded inference backend")
    # Exercise the server default when the client supplied no override.
    mode = args.vision or "overlap"
    if mode != "pixels":
        path = "embed" if mode == "overlap" else "patch"
        if not any(m.get("vision_path") == path and m["vision_overlap_ms"] > 0
                   and m["capture"]["through"]["11"] >= through for m in metrics):
            raise RuntimeError("No matching post-click frame was prepared during token generation")
    print(f"Verified red → {target} through embedded {mode}.")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(probe(), 60))
