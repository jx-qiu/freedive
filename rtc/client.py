"""Stream the Mac to an authenticated freedive agent over WebRTC."""
import argparse
import asyncio
from contextlib import aclosing, asynccontextmanager
import json
import os
from pathlib import Path
import secrets
import sys
import termios
from time import monotonic
from urllib.parse import urlsplit

import aiohttp

from agent.controller import controller, instruction, read_line
from agent.native import CLIENT, ROOT, _launch, _reap
from .link import Link
from .media import VideoTrack, add_video


def connection_options(p):
    p.add_argument("--url", default=os.getenv("FREEDIVE_URL") or "ws://127.0.0.1:8100/rtc")
    p.add_argument("--token-file", type=Path, default=Path(os.getenv("FREEDIVE_TOKEN_FILE") or ".state/rtc.token"))
    p.add_argument("--vision", choices=("pixels", "prepare", "overlap"),
                   default=os.getenv("FREEDIVE_VISION") or None,
                   help="select direct RGB, background CPU preprocessing, or concurrent GPU encoding")


def validate_connection(p, args):
    url = urlsplit(args.url)
    if url.scheme != "ws" or url.hostname not in ("localhost", "127.0.0.1", "::1") or url.username:
        p.error("Use the loopback WebSocket address of an authenticated local or SSH-forwarded service")


def layout_for(displays, tracks):
    return [dict(id=d["id"], shotWidth=d["shotWidth"], shotHeight=d["shotHeight"], track=tracks[d["id"]].id)
            for d in displays]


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
        self.tracks = []
        self.mapping = {}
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
        if len(displays) > len(self.tracks):
            raise RuntimeError("Display count increased. Restart the session to negotiate additional tracks.")
        self.epoch += 1
        self.active = True
        self.finished = False
        self.can_resume = True
        self.mapping = {d["id"]: track for d, track in zip(displays, self.tracks)}
        layout = layout_for(displays, self.mapping)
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
                    self.mapping[event["display"]].push(dict(event, epoch=self.epoch), data)
            elif kind == "result" and self.active:
                self.link.send(dict(event, epoch=self.epoch, op="result"))
            elif kind == "layout":
                self.start(event["displays"], self.next_goal)
                self.next_goal = None
            elif kind == "paused":
                self.active = False
                for track in self.tracks:
                    track.clear()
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
            message = await self.link.read()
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
                    index = list(self.mapping).index(message["sourceDisplay"]) + 1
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

    async def run(self, ws, first, goal):
        for _ in first:
            track = VideoTrack()
            self.tracks.append(track)
            add_video(self.link.pc, track)
        await negotiate(self.link, ws)
        self.start(first, goal)
        jobs = [self.events(), self.commands()]
        if self.panel or self.reader:
            jobs.append(self.controls())
        return await self.link.run(ws, *jobs)


async def negotiate(link, ws):
    try:
        async with asyncio.timeout(35):
            await link.signal(ws, offer=True)
            await link.opened.wait()
    except TimeoutError:
        raise ConnectionError("WebRTC negotiation timed out. Check the TURN and signaling forwards.") from None


@asynccontextmanager
async def authenticated(args):
    """Check server identity and retention settings before starting any capture."""
    token = args.token_file.read_text().strip()
    info = urlsplit(args.url)._replace(scheme="http", path="/info", query="", fragment="").geturl()
    async with aiohttp.ClientSession(headers={"Authorization": "Bearer " + token}) as client:
        async with client.get(info, allow_redirects=False, timeout=10) as response:
            response.raise_for_status()
            config = await response.json()
        yield client, config


def pace_relay(transport):
    """Spread large H.264 bursts across the TCP-to-UDP hop at the TURN relay."""
    # aiortc 1.17.2 packetizes a whole keyframe in one loop without a pacing
    # hook. All displays share the BUNDLE transport. SCTP uses a separate send.
    send = transport._send_rtp
    rate, burst = 8_000_000, 32_000
    available, last = burst, monotonic()

    async def paced(data):
        nonlocal available, last
        now = monotonic()
        available = min(burst, available + (now - last) * rate) - len(data)
        last = now
        if available < 0:
            await asyncio.sleep(-available / rate)
        await send(data)

    transport._send_rtp = paced


@asynccontextmanager
async def signaling(url, client, config):
    async with client.ws_connect(url, heartbeat=15) as ws:
        settings = await ws.receive_json(timeout=10)
        relay = settings.pop("relay")
        if settings != config:
            raise RuntimeError("Server settings changed. Restart to review them.")
        async with aclosing(Link(relay)) as link:
            if relay and "transport=tcp" in relay["urls"]:
                pace_relay(link.pc.sctp.transport)
            yield ws, link


async def session(args, *, panel=None, reader=None, metrics=None):
    task = args.task_id or secrets.token_hex(8)
    # The user can spend arbitrarily long at the panel or on the lock screen.
    # Start signaling only after an instruction and an available desktop.
    async with authenticated(args) as (client, config):
        description = ("Two synthetic displays" if args.fixture else "All active displays") + (
            f" → {args.url} · {config['model']}\n" +
            ("Server saves model images and conversations." if config["trace"] else
             "Server stores text history." if config["persistent"] else "Session memory only."))
        print(description, flush=True)
        if args.task_id and not config["persistent"]:
            raise ValueError("Resuming saved tasks requires --state-dir on the server")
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
            async with signaling(args.url, client, config) as (ws, link):
                frontend = Frontend(args, task, link, proc, panel=panel, reader=reader, metrics=metrics)
                try:
                    return await frontend.run(ws, first["displays"], goal)
                finally:
                    # Swift releases held inputs on EOF, before network teardown.
                    proc.stdin.close()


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
