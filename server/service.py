"""Host one agent per authenticated WebRTC session on the caller's event loop."""
import asyncio
import base64
from contextlib import aclosing, asynccontextmanager, closing
import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import time

from aiohttp import web
from aiortc import MediaStreamError

from agent.loop import Agent
from agent.memory import Memory
from agent.trace import RunTrace
from rtc.link import Link
from rtc.media import decode_meta
from .screen import RemoteScreen

VISION_MODES = ("pixels", "prepare", "overlap")


class Session:
    def __init__(self, link, state_dir, trace):
        self.link = link
        self.model = None
        self.state_dir = state_dir
        self.trace = trace
        self.screen = self.agent = None
        self.media = {}
        self.views = {}

    async def video(self, track):
        while True:
            frame = await track.recv()
            try:
                meta = decode_meta(frame)
            except ValueError:
                # Never guess which capture a damaged or untagged picture represents.
                continue
            if self.screen and self.views.get(track.id) == meta["display"]:
                self.screen.video(meta, frame)

    def send(self, msg):
        # Input can precede the turn metrics, which wait for executor receipts.
        if msg["op"] == "input":
            msg["turn"] = self.agent.next_turn
        elif msg["op"] == "pause":
            msg.update(canResume=not self.agent.idle, turn=self.agent.next_turn - 1)
        self.link.send(msg)

    def layout(self, data):
        displays = data["displays"]
        self.views = {d["track"]: d["id"] for d in displays}
        if len(self.views) != len(displays) or not self.views.keys() <= self.media.keys():
            raise ValueError("Display missing a video track")
        self.screen.layout(data["epoch"], displays)

    async def controls(self):
        while True:
            msg = await self.link.read()
            screen = self.screen
            if msg["op"] == "start":
                if not screen.paused.is_set() or msg["epoch"] <= screen.epoch:
                    raise ValueError("Unexpected resume")
                self.layout(msg)
                if msg.get("goal"):
                    await self.agent.send(msg["goal"])
                elif screen.manual_pause.is_set():
                    screen.allow_resume()
                screen.unlock()
            elif msg["epoch"] == screen.epoch:
                if msg["op"] == "result":
                    screen.result(msg)
                elif msg["op"] == "paused":
                    screen.suspend(msg.get("reason"))
                    if self.model.vision:
                        self.model.vision.finish(None)
                elif msg["op"] == "quit":
                    return

    async def run(self, model_factory, default_vision):
        start = await self.link.read()
        if start["op"] != "start" or not start["goal"]:
            raise ValueError("Missing initial instruction")
        mode = start.get("vision") or default_vision
        if mode not in VISION_MODES:
            raise ValueError("Unknown visual input mode")
        self.model = model_factory(mode)
        vision = self.model.vision
        self.screen = RemoteScreen(self.send, execute=start["execute"], fixture=start.get("fixture", False),
                                   on_frame=vision.offer if vision else None)
        self.layout(start)
        task = start["task"]
        session = secrets.token_hex(8)
        if self.trace:
            self.model.trace = RunTrace(self.state_dir, session, task)
        db = self.state_dir / "tasks.sqlite" if self.state_dir else ":memory:"
        with closing(Memory(db, task, start["goal"], budget=start["budget"])) as memory:
            self.agent = Agent(self.screen, self.model, memory, max_turns=start["turns"],
                               plan=start["plan"], log=lambda _: None,
                               on_metrics=lambda data: self.link.send(
                                   dict(op="metrics", task=task, session=session, metrics=data)))
            tasks = [asyncio.create_task(self.controls()), asyncio.create_task(
                self.agent.run(timeout=start.get("timeout"), interactive=True))]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    t.result()
            finally:
                self.screen.stop("WebRTC session ended")
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if vision:
                    await vision.clear()
                if self.model.trace:
                    self.model.trace.flush_metrics(self.agent.metrics)


def app_for(token, model_factory, *, vision="overlap", state_dir=None, trace=False, turn=None, turn_key=None):
    if not token:
        raise ValueError("An RTC access token is required")
    if vision not in VISION_MODES:
        raise ValueError("FREEDIVE_VISION must be pixels, prepare or overlap")
    if bool(turn) != bool(turn_key):
        raise ValueError("Supply FREEDIVE_TURN and FREEDIVE_TURN_KEY_FILE together")
    if trace and not state_dir:
        raise ValueError("FREEDIVE_TRACE requires FREEDIVE_STATE_DIR")
    app = web.Application()
    settings = dict(model=model_factory(vision).model, trace=trace, persistent=bool(state_dir))
    active = set()

    async def shutdown(app):
        # Stop even a peer still negotiating or waiting on its first frame.
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)

    def authenticate(request):
        if "Origin" in request.headers or not hmac.compare_digest(
                request.headers.get("Authorization", ""), "Bearer " + token):
            raise web.HTTPUnauthorized()

    async def info(request):
        authenticate(request)
        return web.json_response(settings)

    async def connect(request):
        authenticate(request)
        handler = asyncio.current_task()
        active.add(handler)
        try:
            return await negotiate(request)
        finally:
            active.discard(handler)

    async def negotiate(request):
        ws = web.WebSocketResponse(heartbeat=15)
        await ws.prepare(request)
        relay = None
        if turn:
            user = f"{int(time.time()) + 86400}:{secrets.token_hex(8)}"
            password = hmac.digest(turn_key.encode(), user.encode(), hashlib.sha1)
            relay = dict(urls=turn, username=user, credential=base64.b64encode(password).decode())
        await ws.send_json(dict(relay=relay, **settings))
        async with aclosing(Link()) as link:
            session = Session(link, state_dir, trace)

            @link.pc.on("track")
            def track_added(track):
                session.media[track.id] = track

            try:
                async with asyncio.timeout(30):
                    await link.signal(ws, offer=False)
                await link.run(ws, session.run(model_factory, vision),
                               *(session.video(t) for t in session.media.values()))
            except (ConnectionError, MediaStreamError):
                pass
            except Exception as error:
                logging.warning("RTC session failed (%s)", type(error).__name__)
        return ws

    app.on_shutdown.append(shutdown)
    app.router.add_get("/info", info)
    app.router.add_get("/rtc", connect)
    return app


@asynccontextmanager
async def serve(model_factory):
    """Start and stop signaling without installing process-wide signal handlers."""
    token = Path(os.environ["FREEDIVE_TOKEN_FILE"]).read_text().strip()
    port = int(os.getenv("FREEDIVE_PORT", "8100"))
    if not 0 <= port <= 65535:
        raise ValueError("Invalid FREEDIVE_PORT")
    trace = os.getenv("FREEDIVE_TRACE", "0")
    if trace not in ("0", "1"):
        raise ValueError("FREEDIVE_TRACE must be 0 or 1")
    state = os.getenv("FREEDIVE_STATE_DIR")
    state_dir = Path(state) if state else None
    key = os.getenv("FREEDIVE_TURN_KEY_FILE")
    app = app_for(token, model_factory, vision=os.getenv("FREEDIVE_VISION") or "overlap",
                  state_dir=state_dir, trace=trace == "1", turn=os.getenv("FREEDIVE_TURN"),
                  turn_key=Path(key).read_text().strip() if key else None)
    if state_dir:
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
    try:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        yield runner
    finally:
        await runner.cleanup()
