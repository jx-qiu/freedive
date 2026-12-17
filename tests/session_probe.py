"""Opt-in native vLLM integration probe. Only sends synthetic color cards."""
import argparse
import asyncio
from contextlib import aclosing, closing
from io import BytesIO
import json
import os
from time import monotonic

from PIL import Image

from agent.loop import SUMMARY
from agent.memory import Memory
from agent.persistent import ActionSession, SessionModel


def card(color):
    buf = BytesIO()
    Image.new("RGB", (640, 400), color).save(buf, format="JPEG")
    return buf.getvalue()


async def probe(args):
    client = SessionModel(args.base_url, args.model, os.getenv(os.getenv("SKYDIVE_API_KEY_ENV") or "SKYDIVE_API_KEY"))
    with closing(Memory(":memory:", "probe", "Identify card colors.")) as memory:
        async with aclosing(ActionSession(client, memory, SUMMARY)) as session:
            async def ask(color, prompt, expected, sent):
                stream = session.stream("Respond only with one English color word.", prompt, [card(color)], [1])
                reply = "".join([chunk async for chunk in stream]).strip().lower().rstrip(".")
                print(json.dumps(dict(reply=reply, **session.window.diagnostics, **session.window.usage)), flush=True)
                if reply != expected or session.window.diagnostics["images_sent"] != sent:
                    raise RuntimeError("Visual or continuity check failed")

            current = "What is the color of the current card?"
            await ask("blue", current, "blue", 1)
            await ask("red", current, "red", 1)
            await ask("red", "What color was the first card?", "blue", 0)
            await ask("yellow", current, "yellow", 1)
            if session.window.slots < 2:
                raise RuntimeError("Need two model slots to test concurrent summarization")
            # Exercise actual context accounting without filling hundreds of thousands of tokens.
            client.watermark = session.window.used / session.window.limit / 2
            memory.record("seen", "The first card was blue. The current card is yellow.")
            summaries = []
            start = monotonic()
            if await session.boundary(summaries):
                raise RuntimeError("Expected an asynchronous summary")
            memory.record("note", "The marker color is purple.")
            await ask("yellow", current, "yellow", 0)
            await asyncio.wait_for(asyncio.shield(session.rollover), 30)
            if not await session.boundary(summaries) or memory.window_index != 1:
                raise RuntimeError("No summary checkpoint")
            if not summaries or not summaries[-1]["usage"].get("output_tokens"):
                raise RuntimeError("No model summary returned")
            print(json.dumps(dict(summary_ms=summaries[-1]["elapsed_ms"],
                                  switch_ms=round((monotonic()-start)*1000), slots=session.window.slots)))
            await ask("yellow", "What color does the note specify for the marker?", "purple", 1)
            if session.window.diagnostics["context_before"]:
                raise RuntimeError("Expected fresh context after rollover")
    checks = []
    answer = await client.complete("Reply with a single English color.", "Name this color.", [card("green")],
                                   metrics=checks)
    if answer.lower().rstrip(".") != "green" or checks[0]["context_before"]:
        raise RuntimeError("Independent visual check failed")
    print("Native multimodal continuation, compaction and independent verification passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("SKYDIVE_BASE_URL"))
    parser.add_argument("--model", default=os.getenv("SKYDIVE_MODEL"))
    args = parser.parse_args()
    if not args.base_url or not args.model:
        parser.error("supply --base-url and --model")
    asyncio.run(probe(args))
