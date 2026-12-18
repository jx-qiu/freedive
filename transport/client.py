"""Stream the Mac to the freedive agent over a plain WebSocket."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
import secrets
import sys
import termios
from urllib.parse import urlsplit

import aiohttp

from agent.controller import controller, instruction, read_line
from agent.native import CLIENT, ROOT, _launch, _reap
from agent.visual import VISION_MODES
from .link import PROTOCOL_VERSION, WS_PROTOCOL, Link, receive, run


def connection_options(p):
    p.add_argument("--url", default=os.getenv("FREEDIVE_URL") or "ws://127.0.0.1")
    p.add_argument("--vision", choices=VISION_MODES,
                   default=os.getenv("FREEDIVE_VISION") or None,
                   help="DeepSeek demand or experimental overlap, Hy4 pixels (default: server selection)")


def validate_connection(p, args):
    url = urlsplit(args.url)
    if (url.scheme != "ws" or not url.hostname or url.username is not None
            or url.path not in ("", "/") or url.query or url.fragment):
        p.error("Use a plain WebSocket URL such as ws://agent-host")


def layout_for(displays):
    return [dict(id=d["id"], shotWidth=d["shotWidth"], shotHeight=d["shotHeight"]) for d in displays]


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    connection_options(p)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="give the server foreground mouse and keyboard control")
    mode.add_argument("--fixture", action="store_true", help="use two synthetic displays and simulated inputs only")
    p.add_argument("--task")
    p.add_argument("--task-id")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--budget", type=int, default=12000)
    p.add_argument("--turns", type=int, default=10000)
    p.add_argument("--timeout", type=float, default=os.getenv("SKYDIVE_TIMEOUT") or None)
    args = p.parse_args(argv)
    validate_connection(p, args)
    if args.turns < 1 or args.budget < 128 or (args.timeout is not None and not 0 < args.timeout < float("inf")):
        p.error("Invalid turn, memory or time limit")
    if not args.task and (args.fixture or not sys.stdin.isatty()):
        p.error("Supply --task for a noninteractive run")
    return args


@asynccontextmanager
async def native(args, *, overlay=True):
    mode = "--stream-fixture" if args.fixture else "--stream" if args.execute else "--stream-preview"
    proc = await _launch(CLIENT, mode, *(["--overlay"] if args.execute and overlay else []),
                         stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        yield proc
    finally:
        # Drain in-flight video. Swift queues its clean exit behind those pipe writes.
        proc.stdin.close()
        await asyncio.gather(proc.stdout.read(), _reap(proc))


async def header(proc):
    line = await proc.stdout.readline()
    if not line:
        raise RuntimeError("Mac client exited")
    data = json.loads(line)
    if data["event"] == "stopped":
        raise RuntimeError(data["reason"])
    return data


class Frontend:
    def __init__(self, args, task, link, proc, *, panel=None, reader=None, metrics=None):
        self.args = args
        self.task = task
        self.link = link
        self.proc = proc
        self.panel = panel
        self.reader = reader
        self.metrics = metrics
        self.displays = []
        self.epoch = 0
        self.last_input = 0
        self.active = False
        self.paused = asyncio.Event()
        self.manual = False
        self.locked = False
        self.next_goal = None
        self.can_resume = True

    def write(self, **request):
        self.proc.stdin.write(json.dumps(request).encode() + b"\n")

    def start(self, displays, goal):
        self.epoch += 1
        self.active = True
        self.finished = False
        self.can_resume = True
        self.displays = [d["id"] for d in displays]
        layout = layout_for(displays)
        self.link.send(dict(op="start", epoch=self.epoch, displays=layout, task=self.task,
                            goal=goal, execute=self.args.execute or self.args.fixture, fixture=self.args.fixture,
                            turns=self.args.turns, timeout=self.args.timeout,
                            plan=self.args.plan, budget=self.args.budget, vision=self.args.vision))

    def resume(self, text=None):
        self.paused.clear()
        self.manual = False
        self.next_goal = text
        if not self.locked:
            self.write(op="resume")

    async def events(self):
        while True:
            event = await header(self.proc)
            kind = event.pop("event")
            if kind == "video":
                data = await self.proc.stdout.readexactly(event.pop("bytes"))
                if self.active:
                    self.link.push(dict(event, epoch=self.epoch), data)
            elif kind == "result" and self.active:
                self.link.send(dict(event, epoch=self.epoch, op="result"))
            elif kind == "layout":
                self.start(event["displays"], self.next_goal)
                self.next_goal = None
            elif kind == "paused":
                self.active = False
                self.link.video.clear()
                reason = event.get("reason")
                self.link.send(dict(op="paused", epoch=self.epoch, reason=reason))
                if reason is None:
                    self.locked = True
                    continue
                self.manual = True
                self.reason = reason
                if not self.panel:
                    print(reason, flush=True)
                if not self.panel and not self.reader:
                    return 0 if self.finished else 2
                if self.next_goal:
                    self.resume(self.next_goal)
                else:
                    self.paused.set()
            elif kind == "unlocked":
                self.locked = False
                if not self.manual:
                    self.write(op="resume")

    async def commands(self):
        while True:
            message = await self.link.messages.get()
            op = message["op"]
            if op == "metrics":
                entry = message["metrics"]
                if self.metrics:
                    print(json.dumps({"session": message["session"], "task": self.task, **entry}),
                          file=self.metrics, flush=True)
                if self.args.fixture:
                    results = [a["native"]["status"] for a in entry["actions"] if "native" in a]
                    print(f"Turn {entry['turn']} · {entry['images']} views · "
                          f"{', '.join(results) or 'no input'} · {entry['elapsed_ms']} ms", flush=True)
                continue
            if not self.active or message["epoch"] != self.epoch:
                continue
            if op == "input":
                if message["id"] <= self.last_input:
                    continue
                self.last_input = message["id"]
                if not self.args.execute:
                    index = self.displays.index(message["sourceDisplay"]) + 1
                    print(f"  → simulated {message['line']!r} from display {index}", flush=True)
                self.write(op=op, id=message["id"], line=message["line"], display=message["display"],
                           seq=message["seq"], sourceDisplay=message["sourceDisplay"])
            elif op == "pause":
                self.can_resume = message["canResume"]
                self.finished = message["status"] == "finished"
                self.write(op=op, message=message["message"])
            elif op == "cancel":
                self.write(op=op, id=message["id"])
            else:
                raise ValueError("Invalid server operation")
            await self.proc.stdin.drain()

    async def controls(self):
        while True:
            if self.panel:
                await self.paused.wait()
                text = await instruction(self.panel, self.task, self.reason, initial=False,
                                         can_resume=self.can_resume)
            else:
                text = await read_line(self.reader)
            if text == "/quit":
                return 0
            if text == "/stop":
                if self.active:
                    self.write(op="pause", message="Paused by user.")
            elif text == "/resume":
                if self.paused.is_set() and self.can_resume:
                    self.resume()
            elif text:
                if self.paused.is_set():
                    self.resume(text)
                else:
                    self.next_goal = text
                    if self.active:
                        self.write(op="pause", message="New instruction.")

    async def run(self, first, goal):
        self.start(first, goal)
        jobs = [self.events(), self.commands()]
        if self.panel or self.reader:
            jobs.append(self.controls())
        return await run(*jobs)


class ClientLink(Link):
    def __init__(self, ws):
        super().__init__(ws)
        self.messages = asyncio.Queue(maxsize=128)

    async def listen(self):
        # Keep reading even at the instruction panel so ping and close work.
        while True:
            message = await receive(self.ws)
            if not isinstance(message, dict):
                raise ValueError("Expected a control message")
            await self.messages.put(message)

    async def run(self, *jobs):
        return await run(*jobs, self.listen(), self.write())


@asynccontextmanager
async def connect(url):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:
        try:
            ws = await client.ws_connect(url, protocols=(WS_PROTOCOL,), heartbeat=3, compress=0)
        except aiohttp.WSServerHandshakeError as exc:
            required = exc.headers.get("X-Freedive-Protocol", "")
            if exc.status != 409 or not required.isdecimal():
                raise
            required = int(required)
            if required > PROTOCOL_VERSION:
                hint = "Run `git pull` and retry `make doctor`."
            elif required < PROTOCOL_VERSION:
                hint = "Ask the operator to update the Freedive server."
            else:
                raise RuntimeError("Check that the route preserves Sec-WebSocket-Protocol.") from exc
            raise RuntimeError(f"Protocol mismatch (client {PROTOCOL_VERSION}, server {required}). {hint}") from exc
        async with ws:
            if ws.protocol != WS_PROTOCOL:
                raise RuntimeError("Server did not confirm the Freedive protocol. Check the server version and route.")
            async with asyncio.timeout(10):
                config = await receive(ws)
            yield ClientLink(ws), config


async def session(args, *, panel=None, reader=None, metrics=None):
    async with connect(args.url) as (link, config):
        return await link.run(interact(args, link, config, panel, reader, metrics))


async def interact(args, link, config, panel, reader, metrics):
    task = args.task_id or secrets.token_hex(8)
    description = ("Two synthetic displays" if args.fixture else "All active displays") + (
        f" → {args.url} · {config['model']}\n" +
        ("Server saves model images and conversations." if config["trace"] else
         "Server stores text history." if config["persistent"] else "Session memory only."))
    print(description, flush=True)
    if args.task_id and not config["persistent"]:
        raise ValueError("Resuming saved tasks requires FREEDIVE_STATE_DIR on the server")
    goal = args.task
    while not goal or goal in ("/resume", "/stop"):
        if panel:
            goal = await instruction(panel, task, description + "\nMove the mouse or press a key to pause.",
                                     initial=True, can_resume=False)
        elif reader:
            print("Ready for an instruction", flush=True)
            goal = await read_line(reader)
        else:
            raise ValueError("Supply an initial instruction")
    if goal == "/quit":
        return 0
    async with native(args) as proc:
        first = await header(proc)
        while first["event"] == "paused" and not first.get("reason"):
            if (await header(proc))["event"] != "unlocked":
                raise RuntimeError("Desktop unavailable")
            proc.stdin.write(b'{"op":"resume"}\n')
            first = await header(proc)
        if first["event"] != "layout":
            raise RuntimeError(first.get("reason", "Expected a display layout"))
        frontend = Frontend(args, task, link, proc, panel=panel, reader=reader, metrics=metrics)
        return await frontend.run(first["displays"], goal)


async def main(args):
    state = ROOT / ".state"
    state.mkdir(exist_ok=True)
    interactive = sys.stdin.isatty() and not args.fixture
    with (state / "metrics.jsonl").open("a") as metrics:
        if not interactive:
            return await session(args, metrics=metrics)
        if args.execute:
            try:
                async with controller() as panel:
                    return await session(args, panel=panel, metrics=metrics)
            finally:
                termios.tcflush(sys.stdin, termios.TCIFLUSH)
        reader = asyncio.StreamReader()
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
        try:
            return await session(args, reader=reader, metrics=metrics)
        finally:
            transport.close()


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(asyncio.run(main(options())))
    except (OSError, ValueError, RuntimeError, aiohttp.ClientError) as exc:
        sys.exit(f"freedive: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
