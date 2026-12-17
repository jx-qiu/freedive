"""Operate all Mac displays with one or more text instructions."""
import argparse
import asyncio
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
from .trace import RunTrace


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
                        help="optional active seconds per instruction, excluding pauses (SKYDIVE_TIMEOUT)")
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
    """A terminal paste can span several lines, including a final newline."""
    buffer = bytearray()
    pasting = False
    while data := await reader.readline():
        while data:
            chunk, marker, data = data.partition(b"\x1b[201~" if pasting else b"\x1b[200~")
            buffer.extend(chunk)
            if marker:
                pasting = not pasting
        if pasting:
            continue
        text = buffer.decode().replace("\r\n", "\n").replace("\r", "\n").strip()
        if text:
            return text
        buffer.clear()
    return "/quit"


async def session(args, model, state, reader=None, log=print, *, panel=None):
    """One desktop and inference session per instruction, including its pauses."""
    task_id = args.task_id or secrets.token_hex(6)
    log(f"Session {task_id!r}")
    if reader:
        log("Enter instructions at any time. /stop pauses, /resume continues, /quit exits.")
    initial = args.task
    memory = None
    interactive = bool(reader or panel)
    pending = asyncio.create_task(read_line(reader)) if reader else None
    disconnected = asyncio.create_task(panel.wait()) if panel else None
    if panel:
        message = (f"All active displays will be sent to {model.url.hostname} · {args.model}\n"
                   "Screenshots and model conversations are saved locally.\n"
                   "Move the mouse or press a key to pause.")

    async def terminal_line():
        nonlocal pending
        text = await asyncio.shield(pending)
        pending = asyncio.create_task(read_line(reader)) if text != "/quit" else None
        return text

    async def controls(screen):
        """Resume in place. Only a new instruction or quit ends the current run."""
        while True:
            if panel:
                await screen.manual_pause.wait()
                text = await instruction(panel, task_id, f"Paused · {screen.pause_reason}",
                                         initial=False, can_resume=True)
            else:
                text = await terminal_line()
            if text == "/stop":
                if not screen.manual_pause.is_set():
                    await screen.pause("User requested a pause.")
            elif text == "/resume":
                if screen.manual_pause.is_set():
                    screen.allow_resume()
            else:
                return text

    async def run_instruction(screen):
        nonlocal initial
        model.trace = RunTrace(state, screen.session, task_id)
        agent = Agent(screen, model, memory, max_turns=args.turns, plan=args.plan, log=log)
        try:
            if not interactive:
                result = await agent.run(timeout=args.timeout)
                if args.execute:
                    paused = isinstance(result, Assistance)
                    await screen.report(result.message if paused else result, paused=paused)
                return result

            work = asyncio.create_task(agent.run(timeout=args.timeout, interactive=True))
            control = asyncio.create_task(controls(screen))
            try:
                waiting = (work, control, disconnected) if disconnected else (work, control)
                await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if disconnected and disconnected.done():
                    initial = "/quit"
                    return
                if control.done():
                    initial = control.result()
                    if not work.done():
                        memory.record("interrupted", "New input. Recheck the screen before continuing.")
                        return
                return work.result()
            finally:
                work.cancel()
                control.cancel()
                await asyncio.gather(work, control, return_exceptions=True)
        finally:
            model.trace.flush_metrics(agent.metrics)

    try:
        while initial or interactive:
            if initial:
                text, initial = initial, None
            elif panel:
                if disconnected.done():
                    return
                text = await instruction(panel, task_id, message, initial=memory is None, can_resume=False)
            else:
                log("Ready for an instruction")
                text = await terminal_line()
            if text == "/quit":
                return
            if text in ("/stop", "/resume"):
                message = "No active instruction. Enter a new instruction."
                log(message)
                if not interactive:
                    return 2
                continue
            if memory:
                memory.instruct(text)
            else:
                memory = Memory(state / "tasks.sqlite", task_id, text, budget=args.budget)
            try:
                async with Desktop(execute=args.execute) as screen:
                    result = await run_instruction(screen)
                if result is None:
                    continue
                if isinstance(result, Assistance):
                    log(f"Paused · {result.message}")
                    return 2
                message = f"Finished · {result}"
            except (RuntimeError, TimeoutError) as error:
                if not interactive:
                    raise
                message = f"Stopped · {str(error) or 'Timed out'}"
            log(message)
    finally:
        if memory:
            memory.close()
        for task in (pending, disconnected):
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


async def main(args):
    key = os.environ.get(args.api_key_env)
    interactive = sys.stdin.isatty()
    if not interactive and not args.task:
        raise ValueError("Supply --task when running without a terminal")
    os.umask(0o077)
    state = ROOT / ".state"
    state.mkdir(exist_ok=True)
    model = SessionModel(args.base_url, args.model, key, watermark=args.watermark)
    mode = "Foreground control · physical input pauses the agent" if args.execute else "Preview only"
    print(f"{mode} · all active displays sent to {model.url.hostname}"
          f" · {args.model!r} · persistent vLLM · screenshots and conversations saved in .state/runs", flush=True)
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
    bracketed = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
    try:
        if bracketed:
            print("\x1b[?2004h", end="", flush=True)
        await session(args, model, state, reader)
    finally:
        transport.close()
        if bracketed:
            print("\x1b[?2004l", end="", flush=True)


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(options())))
    except KeyboardInterrupt:
        sys.exit("Stopped")
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(f"Stopped · {error}")
