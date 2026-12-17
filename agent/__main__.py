"""Operate all Mac displays with one or more text instructions."""
import argparse
import asyncio
import json
import math
import os
import secrets
import sys
import termios

from .controller import controller, instruction
from .desktop import Desktop, ROOT
from .loop import DEFAULT_TURNS, Agent, Assistance
from .memory import Memory
from .persistent import SessionModel


def options(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent", description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("SKYDIVE_BASE_URL"),
                        help="loopback vLLM gateway root (/v1) or WebSocket URL (/v1/skydive)")
    parser.add_argument("--model", default=os.environ.get("SKYDIVE_MODEL"))
    parser.add_argument("--watermark", type=float, default=.80, help="session compaction fraction (default 0.80)")
    parser.add_argument("--api-key-env", default=os.getenv("SKYDIVE_API_KEY_ENV") or "SKYDIVE_API_KEY",
                        help="environment variable for the optional API key (default SKYDIVE_API_KEY)")
    parser.add_argument("--execute", action="store_true", help="control the real mouse and keyboard in the foreground")
    parser.add_argument("--plan", action="store_true", help="request an initial text plan before observing")
    parser.add_argument("--task", help="initial instruction (otherwise use the live panel or preview terminal)")
    parser.add_argument("--task-id", help="continue a previous session with its saved memory")
    parser.add_argument("--turns", type=int, default=DEFAULT_TURNS,
                        help="maximum turns per instruction (default %(default)s)")
    parser.add_argument("--timeout", type=float, default=os.getenv("SKYDIVE_TIMEOUT") or None,
                        help="optional active seconds per instruction, excluding lock time (SKYDIVE_TIMEOUT)")
    parser.add_argument("--budget", type=int, default=12000, help="estimated text tokens for task memory")
    args = parser.parse_args(argv)
    if not args.base_url or not args.model:
        parser.error("provide --base-url and --model or set SKYDIVE_BASE_URL and SKYDIVE_MODEL")
    if not args.api_key_env.isidentifier():
        parser.error("--api-key-env must be an environment variable name")
    if args.turns < 1:
        parser.error("--turns must be positive")
    if args.timeout is not None and not (0 < args.timeout < math.inf):
        parser.error("--timeout must be a finite positive number of seconds")
    return args


async def read_line(reader):
    while data := await reader.readline():
        if text := data.decode().strip():
            return text
    return "/quit"


async def operate(screen, args, model, memory, state, log):
    """One agent and one desktop session span all automatic lock pauses."""
    agent = Agent(screen, model, memory, max_turns=args.turns, plan=args.plan, log=log)
    try:
        return await agent.run(timeout=args.timeout)
    finally:
        with (state / "metrics.jsonl").open("a") as file:
            for event in agent.metrics:
                print(json.dumps({"task": memory.task_id, "session": screen.session,
                                  "reasoning_effort": "none", **event}), file=file)


async def run_instruction(args, model, memory, incoming, state, log, *, panel=False):
    async with Desktop(execute=args.execute) as screen:
        work = asyncio.create_task(operate(screen, args, model, memory, state, log))
        try:
            if incoming:
                await asyncio.wait((work, incoming), return_when=asyncio.FIRST_COMPLETED)
                if not work.done():
                    memory.record("interrupted", "New input. Recheck the screen before continuing.")
                    return
            result = await work
            if args.execute and not panel:
                paused = isinstance(result, Assistance)
                await screen.report(memory.task_id, result.message if paused else result,
                                    paused=paused, incoming=incoming)
            return result
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)


async def session(args, model, state, reader=None, log=print, *, panel=None):
    """Keep one memory across completions, corrections and explicit stops."""
    task_id = args.task_id or secrets.token_hex(6)
    log(f"Session {task_id!r}")
    if reader:
        log("Enter instructions at any time. /stop pauses, /resume continues, /quit exits.")
    initial = args.task
    memory = None
    incoming = asyncio.create_task(read_line(reader)) if reader else None
    if panel:
        incoming = asyncio.create_task(panel.wait())
        message = (f"All active displays will be sent to {model.url.hostname} · {args.model}\n"
                   "Move the mouse or press a key to take over.")
        can_resume = False
    try:
        while initial or incoming:
            if initial:
                text, initial = initial, None
            elif panel:
                if incoming.done():
                    return
                text = await instruction(panel, task_id, message, initial=memory is None,
                                         can_resume=can_resume)
            else:
                if not incoming.done():
                    log("Ready for an instruction")
                text = await incoming
                if text != "/quit":
                    incoming = asyncio.create_task(read_line(reader))
            if text == "/quit":
                return
            if text == "/stop":
                message = "Paused"
                log(message)
                continue
            if text == "/resume":
                if not memory:
                    message = "Enter an instruction first"
                    log(message)
                    continue
            elif memory:
                memory.instruct(text)
            else:
                memory = Memory(state / "tasks.sqlite", task_id, text, budget=args.budget)
            try:
                result = await run_instruction(args, model, memory, incoming, state, log, panel=bool(panel))
                if result is None:
                    continue
                can_resume = isinstance(result, Assistance)
                message = f"Paused · {result.message}" if can_resume else f"Finished · {result}"
                log(message)
                if not incoming and can_resume:
                    return 2
            except (RuntimeError, TimeoutError) as error:
                if not incoming:
                    raise
                can_resume = True
                message = f"Stopped · {str(error) or 'Timed out'}"
                log(message)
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
    model = SessionModel(args.base_url, args.model, key, watermark=args.watermark)
    mode = "Foreground control · physical input stops the agent" if args.execute else "Preview only"
    print(f"{mode} · all active displays sent to {model.url.hostname}"
          f" · {args.model!r} · persistent vLLM", flush=True)
    if not interactive:
        return await session(args, model, state)
    if args.execute:
        # No live stdin reader or scrolling transcript under the agent's pointer.
        try:
            async with controller() as panel:
                return await session(args, model, state, panel=panel, log=lambda _: None)
        finally:
            # Typed keys must not become shell commands when the launcher returns.
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    reader = asyncio.StreamReader()
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    try:
        await session(args, model, state, reader)
    finally:
        transport.close()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(options())))
    except KeyboardInterrupt:
        sys.exit("Stopped")
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(f"Stopped · {error}")
