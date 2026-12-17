"""Operate the full Mac display with one or more text instructions."""
import argparse
import asyncio
from contextlib import aclosing
import json
import os
import secrets
import sys

from .desktop import Desktop, ROOT
from .loop import DEFAULT_TURNS, Agent
from .memory import Memory
from .persistent import SessionModel
from .responses import Responses


def options(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent", description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("SKYDIVE_BASE_URL"),
                        help="Responses API root including /v1, or full endpoint")
    parser.add_argument("--model", default=os.environ.get("SKYDIVE_MODEL"))
    parser.add_argument("--backend", choices=("responses", "session"),
                        default=os.getenv("SKYDIVE_BACKEND") or "responses", help="inference backend")
    parser.add_argument("--watermark", type=float, default=.80, help="session compaction fraction (default 0.80)")
    parser.add_argument("--api-key-env", default=os.getenv("SKYDIVE_API_KEY_ENV") or "SKYDIVE_API_KEY",
                        help="environment variable for the optional API key (default SKYDIVE_API_KEY)")
    parser.add_argument("--reasoning", choices=("none", "adaptive"), default=os.getenv("SKYDIVE_REASONING") or "none",
                        help="use adaptive only if the endpoint supports native adaptive effort")
    parser.add_argument("--execute", action="store_true", help="act in background apps with a separate cursor")
    parser.add_argument("--plan", action="store_true", help="request an initial text plan before observing")
    parser.add_argument("--task", help="initial instruction (otherwise read from the terminal)")
    parser.add_argument("--task-id", help="continue a previous session with its saved memory")
    parser.add_argument("--turns", type=int, default=DEFAULT_TURNS,
                        help="maximum turns per instruction (default %(default)s)")
    parser.add_argument("--timeout", type=float, default=180, help="seconds per instruction, excluding idle time")
    parser.add_argument("--budget", type=int, default=12000, help="estimated text tokens for task memory")
    args = parser.parse_args(argv)
    if not args.base_url or not args.model:
        parser.error("provide --base-url and --model or set SKYDIVE_BASE_URL and SKYDIVE_MODEL")
    if not args.api_key_env.isidentifier():
        parser.error("--api-key-env must be an environment variable name")
    if args.turns < 1 or not args.timeout > 0:
        parser.error("--turns and --timeout must be positive")
    return args


async def read_line(reader):
    while data := await reader.readline():
        if text := data.decode().strip():
            return text
    return "/quit"


async def run_instruction(args, model, memory, incoming, state, log):
    # Only capture during active work. A fresh native connection also drops
    # queued events and old observations between two user instructions.
    async with Desktop(execute=args.execute) as screen:
        agent = Agent(screen, model, memory, max_turns=args.turns, plan=args.plan, log=log)
        work = asyncio.create_task(agent.run())
        try:
            async with asyncio.timeout(args.timeout):
                if incoming:
                    await asyncio.wait((work, incoming), return_when=asyncio.FIRST_COMPLETED)
                    if not work.done():
                        memory.record("interrupted", "New input. Recheck the screen before continuing.")
                        return
                result = await work
                log(f"Finished · {result!r}")
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
            with (state / "metrics.jsonl").open("a") as file:
                for event in agent.metrics:
                    print(json.dumps({"task": memory.task_id, "session": screen.session,
                                      "reasoning_effort": args.reasoning, **event}), file=file)


async def session(args, model, state, reader=None, log=print):
    """Keep one memory across completions, corrections and explicit stops."""
    task_id = args.task_id or secrets.token_hex(6)
    log(f"Session {task_id!r}")
    if reader:
        if args.execute and os.getenv("SKYDIVE_FOREGROUND") == "1":
            log("Use the overlay Stop button before typing. /resume continues, /quit exits.")
        else:
            log("Enter instructions at any time. /stop pauses, /resume continues, /quit exits.")
    initial = args.task
    memory = None
    incoming = asyncio.create_task(read_line(reader)) if reader else None
    try:
        while initial or incoming:
            if initial:
                text, initial = initial, None
            else:
                if not incoming.done():
                    log("Ready for an instruction")
                text = await incoming
                if text == "/quit":
                    return
                incoming = asyncio.create_task(read_line(reader))
            if text == "/stop":
                log("Paused")
                continue
            if text == "/resume":
                if not memory:
                    log("Enter an instruction first")
                    continue
            elif memory:
                memory.instruct(text)
            else:
                memory = Memory(state / "tasks.sqlite", task_id, text, budget=args.budget)
            try:
                await run_instruction(args, model, memory, incoming, state, log)
            except (RuntimeError, TimeoutError) as error:
                if not reader:
                    raise
                log(f"Stopped · {str(error) or 'Timed out'}")
    finally:
        if memory:
            memory.close()
        if incoming:
            incoming.cancel()
            await asyncio.gather(incoming, return_exceptions=True)


async def main(args):
    key = os.environ.get(args.api_key_env)
    interactive = sys.stdin.isatty()
    if not interactive and not args.task:
        raise ValueError("Supply --task when running without a terminal")
    os.umask(0o077)
    state = ROOT / ".state"
    state.mkdir(exist_ok=True)
    if args.backend == "session":
        client = SessionModel(args.base_url, args.model, key, reasoning=args.reasoning, watermark=args.watermark)
    else:
        client = Responses(args.base_url, args.model, key, reasoning=args.reasoning)
    async with aclosing(client) as model:
        await model.detect_vllm()
        mode = "Background control" if args.execute else "Preview only"
        if args.execute and os.getenv("SKYDIVE_FOREGROUND") == "1":
            mode = "Unattended control (can change keyboard focus)"
        print(f"{mode} · full display and targeted window (even if covered) sent to {model.url.hostname}"
              f" · {args.model!r} · reasoning {args.reasoning}"
              + (" · persistent vLLM" if args.backend == "session" else
                 " · vLLM action grammar" if model.vllm else ""), flush=True)
        if not interactive:
            return await session(args, model, state)
        reader = asyncio.StreamReader()
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
        try:
            await session(args, model, state, reader)
        finally:
            transport.close()


if __name__ == "__main__":
    try:
        asyncio.run(main(options()))
    except KeyboardInterrupt:
        sys.exit("Stopped")
    except TimeoutError:
        sys.exit("Timed out waiting for the desktop or the model.")
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(f"Stopped · {error}")
