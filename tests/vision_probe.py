"""Compare fresh images and overlapped vision on the gateway host. Synthetic inputs only."""
import argparse
import asyncio
from contextlib import aclosing
import json
import random
import secrets
from statistics import median
from time import monotonic

from PIL import Image, ImageDraw

from agent.persistent import SessionModel
from agent.vision import RGB, _jpeg


def card(color, seed):
    rng = random.Random(seed)
    image = Image.new("RGB", (1536, 960), color)
    draw = ImageDraw.Draw(image)
    for y in range(40, 940, 26):
        text = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz   ", k=134))
        draw.text((20, y), text, fill="white", font_size=16)
    return image


async def trial(model, mode, target, expected):
    # A deliberately long language response makes it possible to check whether
    # encoding ran during generation, without sleeping or changing the model.
    system = "Answer the user's current instruction concisely."
    async with aclosing(model.window()) as window:
        first = Image.new("RGB", (512, 512), "grey")
        start_image = _jpeg(first) if mode == "jpeg" else RGB(first)
        candidate = None
        prepare_ms = 0
        async for _ in window.stream(system, "List the integers from 1 to 140, separated by commas.",
                                     [start_image], prefix="", identities=[1]):
            if mode in ("overlap", "prepare") and candidate is None:
                begin = monotonic()
                candidate = RGB(target)
                model.vision.offer(1, candidate)
                prepare_ms = round((monotonic() - begin) * 1000, 2)
        decode_ms = window.diagnostics.get("stream_span_ms", 0)
        start = monotonic()
        if candidate is None:
            candidate = _jpeg(target) if mode == "jpeg" else RGB(target)
        output = "".join([part async for part in window.stream(
            system, "What is the background color now? One word.", [candidate], prefix="", identities=[1])])
        total_ms = round((monotonic() - start) * 1000, 2)
        stats = window.diagnostics
        if expected not in output.lower() or (mode != "jpeg" and stats["jpeg_bytes_sent"]):
            raise RuntimeError(f"{mode} failed to identify the new image or used JPEG")
        return dict(mode=mode, total_ms=total_ms, prior_decode_ms=decode_ms, candidate_ms=prepare_ms,
                    combined_ms=round(decode_ms + total_ms, 2),
                    input_tokens=window.usage["input_tokens"], **{k: stats[k] for k in (
                        "render_ms", "ttft_ms", "vision_path", "vision_wait_ms", "vision_ready",
                        "vision_encode_ms", "vision_overlap_ms", "vision_errors") if k in stats})


async def run(args):
    modes = ["jpeg", "pixels", "prepare", "overlap"]
    samples = {mode: [] for mode in modes}
    models = {mode: SessionModel(args.base_url, args.model, vision=None if mode == "jpeg" else mode)
              for mode in modes}
    try:
        seed = secrets.randbits(40)
        for i in range(args.rounds + 1):
            color = ("blue", "red")[i % 2]
            image = card(color, seed + i)
            for mode in modes:
                row = await trial(models[mode], mode, image, color)
                print(json.dumps(dict(round=i, **row)), flush=True)
                if i:
                    samples[mode].append(row)
            modes.append(modes.pop(0))
    finally:
        for model in models.values():
            if model.vision:
                await model.vision.clear()
    for mode, rows in samples.items():
        stats = {key: median(r.get(key, 0) for r in rows)
                 for key in ("total_ms", "ttft_ms", "render_ms", "vision_overlap_ms", "prior_decode_ms", "combined_ms")}
        print(json.dumps(dict(median=mode, **stats)))
    for mode, path in (("prepare", "patch"), ("overlap", "embed")):
        if not any(r["vision_path"] == path and r["vision_overlap_ms"] > 0 for r in samples[mode]):
            raise RuntimeError(f"No confirmed {mode} overlap with the preceding token stream")
    for group in zip(*samples.values(), strict=True):
        if len({r["input_tokens"] for r in group}) != 1:
            raise RuntimeError("Visual token counts differ between modes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--rounds", type=int, default=5)
    asyncio.run(run(parser.parse_args()))
