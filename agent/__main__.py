"""Run a contained AppKit demonstration or an explicitly selected Mac app."""
import argparse
import asyncio
from contextlib import AsyncExitStack, closing
import getpass
import json
import os
from pathlib import Path
import secrets
import sys

from .desktop import Desktop, Fixture, ROOT
from .loop import Agent
from .memory import Memory
from .responses import Responses

DEFAULT_TASK = 'Search the team directory for "Jev". Verify the filtered search result heading before finishing.'


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="scripted loopback Responses test, fixture only")
    parser.add_argument("--base-url", default=os.environ.get("SKYDIVE_BASE_URL"),
                        help="Responses API root including /v1, or full endpoint")
    parser.add_argument("--model", default=os.environ.get("SKYDIVE_MODEL"))
    parser.add_argument("--app", help="one named Mac app to capture and control (default: internal test window)")
    parser.add_argument("--execute", action="store_true", help="approve each action on the selected Mac app")
    parser.add_argument("--task", help="text instruction, required with --app")
    parser.add_argument("--task-id", help="resume memory for the same task and goal")
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=180, help="session deadline in seconds")
    parser.add_argument("--budget", type=int, default=12000, help="estimated text tokens for task memory")
    parser.add_argument("--hold", type=float, default=2, help="keep the test window open after success in seconds")
    parser.add_argument("--snapshot", type=Path, help="save the test window's last JPEG")
    args = parser.parse_args()
    if args.offline and (args.app or args.task or args.execute):
        parser.error("--offline only runs the built-in task in the test window")
    if args.app is not None and (not args.app.strip() or not args.task or args.snapshot):
        parser.error("--app needs an app name and --task. Snapshots are limited to the test window.")
    if args.execute and not args.app:
        parser.error("--execute needs --app")
    if not args.offline and (not args.base_url or not args.model):
        parser.error("provide --base-url and --model or use --offline")
    if not (1 <= args.turns <= 500 and 0 < args.timeout <= 3600 and 0 <= args.hold <= 300):
        parser.error("invalid --turns, --timeout or --hold")
    return args


async def main(args):
    os.umask(0o077)
    state = ROOT / ".state"
    state.mkdir(exist_ok=True)
    goal = args.task or DEFAULT_TASK
    task_id = args.task_id or secrets.token_hex(6)
    print(f"Task {task_id!r}", flush=True)
    async with AsyncExitStack() as stack:
        if args.offline:
            from .demo_server import demo_server
            url = await stack.enter_async_context(demo_server())
            model = Responses(url, "fixture-script", "local-only")
            print("Offline · scripted Responses endpoint · only the test window")
        else:
            key = os.environ.get("SKYDIVE_API_KEY")
            if not key:
                if not sys.stdin.isatty():
                    raise ValueError("Set SKYDIVE_API_KEY in this shell")
                key = getpass.getpass("Responses API key (hidden): ")
            model = Responses(args.base_url, args.model, key, system_curl=True)
            print(f"Responses · {model.url.host} · {args.model!r} · target {args.app or 'test window'!r}")
        await stack.enter_async_context(model)
        memory = stack.enter_context(closing(Memory(state / "tasks.sqlite", task_id, goal, budget=args.budget)))
        screen = Desktop(args.app, args.execute) if args.app else Fixture()
        await stack.enter_async_context(screen)
        agent = Agent(screen, model, memory, max_turns=args.turns, log=lambda text: print(text, flush=True))
        try:
            async with asyncio.timeout(args.timeout):
                result = await agent.run()
            if isinstance(screen, Fixture):
                if not args.task and screen.result != "Results for Jev":
                    raise RuntimeError(f"Verification failed. Directory showed {screen.result!r}")
                print(f"Directory readback · {screen.result!r}", flush=True)
                await asyncio.sleep(args.hold)
            print(f"Finished · {result!r}", flush=True)
        finally:
            if args.snapshot and screen.frames:
                screen.frames[-1].pixels.save(args.snapshot, "JPEG", quality=92)
            with (state / "metrics.jsonl").open("a") as file:
                for event in agent.metrics:
                    print(json.dumps({"task": task_id, **event}), file=file)


if __name__ == "__main__":
    try:
        asyncio.run(main(options()))
    except KeyboardInterrupt:
        sys.exit("Stopped")
    except TimeoutError:
        sys.exit("Timed out waiting for a frame, action or task. Check the target and permissions.")
    except (ValueError, RuntimeError, OSError, EOFError) as error:
        sys.exit(f"Stopped · {error}")

