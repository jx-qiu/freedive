"""Check local permissions and exercise the server with synthetic displays."""
import asyncio
from io import StringIO
import json
import os
import sys

import aiohttp

from agent.native import CLIENT, _launch
from .client import options, session

TASK = ("Click the blue display exactly once on your first turn. "
        "If display 1 is blue, send click 1 640 400. If display 2 is blue, send click 2 400 300.\n"
        "On the next turn report both background colors in display order. The colors stay the same.")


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
        raise RuntimeError("The model missed the center of display 2. Rerun make doctor.")
    return any(row["capture"]["epoch"] == click["epoch"]
               and row["capture"]["through"][str(target)] >= click["id"]
               and row["capture"]["confirmed"][str(target)] >= click["finished"] for row in rows)


async def check_server(args):
    metrics = StringIO()
    if await session(args, metrics=metrics):
        raise RuntimeError("The model stopped before completing the synthetic task")
    confirmed = check_inputs([json.loads(line) for line in metrics.getvalue().splitlines()])
    print("Verified one simulated click on display 2 at (400, 300).")
    print("Post-click video observed." if confirmed else "No post-click frame before the model finished.")


async def main():
    print("Checking Mac permissions and displays", flush=True)
    client = await _launch(CLIENT, "doctor")
    mac_ok = await client.wait() == 0

    # The fixture can run even when macOS has denied desktop access.
    args = options(["--fixture", "--timeout", "40", "--turns", "6", "--task", TASK])
    print(f"\nChecking the agent at {args.url} with simulated input", flush=True)
    try:
        await check_server(args)
    except (OSError, aiohttp.ClientError) as exc:
        sys.exit(f"Connection failed · {exc}\nCheck FREEDIVE_URL and the agent server.")
    except (RuntimeError, ValueError) as exc:
        sys.exit(f"Server check failed · {exc}")

    if not mac_ok:
        sys.exit("Server check passed. Fix the Mac checks above and rerun make doctor.")
    print("\nReady. Run make live.")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(130)
