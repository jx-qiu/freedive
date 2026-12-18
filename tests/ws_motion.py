"""One changing synthetic H.264 screen. All inputs terminate in this process."""
import asyncio
import secrets
from time import monotonic

from PIL import Image

from transport.client import connect, options
from .ws_bench import encode, encoder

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
    target = secrets.choice(["blue", "yellow"])
    cards = [keyframe("red"), keyframe(target)]
    click, through = None, 0
    captured = monotonic()
    metrics = []

    async def video(link):
        seq = 0
        while True:
            seq += 1
            link.push(dict(display=11, epoch=1, seq=seq, captured=captured, confirmed=monotonic(),
                            through=through, held=[], pending=0, key=True, cursor=[11, 400, 300]),
                       cards[int(click is not None)])
            await asyncio.sleep(.05)

    async def controls(link):
        nonlocal click, captured, through
        link.send(dict(op="start", epoch=1, task=secrets.token_hex(8), goal=TASK,
                       displays=[dict(id=11, shotWidth=800, shotHeight=600)],
                       execute=True, fixture=True, turns=6, plan=False, budget=12000,
                       timeout=30, vision=args.vision))
        while True:
            event = await link.messages.get()
            if event["op"] == "input":
                line = event["line"]
                if line == "click 400 300" and click is None:
                    click = event["id"]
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
                if click is None or event["status"] != "finished" or target not in result.lower():
                    raise RuntimeError("The model did not verify the changed card")
                break

    async with connect(args.url) as (link, _):
        await link.run(controls(link), video(link))
    if not metrics or any(m["backend"] != "embedded" for m in metrics):
        raise RuntimeError("Expected the embedded inference backend")
    mode = metrics[0]["vision_mode"]
    path = "pixels" if mode == "pixels" else "embed"
    changed = [m for m in metrics if m["vision_path"] == path and m["capture"]["through"]["11"] >= click]
    if not changed:
        raise RuntimeError("No matching post-click frame reached the model")
    if mode == "demand" and any(m["speculative_bytes"] or m["vision_overlap_ms"] for m in metrics):
        raise RuntimeError("Demand mode performed speculative encoding")
    if mode == "overlap" and not any(m["vision_overlap_ms"] > 0 for m in changed):
        raise RuntimeError("No matching post-click frame was prepared during token generation")
    print(f"Verified red → {target} through embedded {mode}.")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(probe(), 60))
