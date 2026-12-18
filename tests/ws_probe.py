"""Exercise the deployed model on synthetic Mac displays with simulated input."""
import asyncio
from io import StringIO
import json
import os
import sys

import aiohttp

from transport.client import options, session

TASK = ("Click the center of the blue display exactly once. Then report both colors in display order. "
        "The cards stay the same color when clicked.")


def check_inputs(rows):
    if not rows or len(rows[0]["displays"]) != 2:
        raise RuntimeError("Missing dual-display observations")
    target = rows[0]["displays"][1]["display_id"]
    actions = [a for row in rows for a in row["actions"]]
    if any(a.get("native", {}).get("status") != "simulated" for a in actions):
        raise RuntimeError("Missing or failed simulated input receipt")
    inputs = [a for a in actions if a["verb"] != "move"]
    if [a["verb"] for a in inputs] != ["click"]:
        raise RuntimeError(f"Expected one click. Received {[a['verb'] for a in inputs]}")
    click = inputs[0]["native"]
    if click["display"] != target or click.get("point") != [400, 300]:
        raise RuntimeError("Click missed the center of the second display")
    return any(row["capture"]["epoch"] == click["epoch"]
               and row["capture"]["through"][str(target)] >= click["id"]
               and row["capture"]["confirmed"][str(target)] >= click["finished"] for row in rows)


async def probe():
    args = options(["--fixture", "--timeout", "40", "--turns", "6", "--task", TASK])
    metrics = StringIO()
    if await session(args, metrics=metrics):
        raise RuntimeError("Probe stopped before completion")
    confirmed = check_inputs([json.loads(line) for line in metrics.getvalue().splitlines()])
    print("Verified one simulated click on display 2 at (400, 300).")
    print("Post-click video observed." if confirmed else "No post-click frame before the model finished.")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        asyncio.run(probe())
    except (OSError, RuntimeError, ValueError, aiohttp.ClientError) as exc:
        sys.exit(f"WebSocket probe failed · {exc}")
