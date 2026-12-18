"""Run one freedive agent per authenticated WebRTC connection, next to vLLM."""
import argparse
import asyncio
import base64
from contextlib import aclosing, closing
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
from agent.persistent import SessionModel
from agent.trace import RunTrace
from agent.visual import VisualPipeline
from rtc.link import Link
from rtc.media import decode_meta
from .screen import RemoteScreen


class Session:
    def __init__(self, link, model, state_dir, trace):
        self.link = link
        self.model = model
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
        if msg["op"] == "pause":
            msg["canResume"] = not self.agent.idle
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

    async def run(self):
        start = await self.link.read()
        if start["op"] != "start" or not start["goal"]:
            raise ValueError("Missing initial instruction")
        if mode := start.get("vision"):
            if mode not in ("pixels", "prepare", "overlap"):
                raise ValueError("Unknown visual input mode")
            self.model.vision = VisualPipeline(self.model, mode)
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


def app_for(token, model_factory, *, state_dir=None, trace=False, turn=None, turn_key=None):
    if not token:
        raise ValueError("An RTC access token is required")
    app = web.Application()

    def authenticate(request):
        if "Origin" in request.headers or not hmac.compare_digest(
                request.headers.get("Authorization", ""), "Bearer " + token):
            raise web.HTTPUnauthorized()

    def settings(model):
        return dict(model=model.model, trace=trace, persistent=bool(state_dir))

    async def info(request):
        authenticate(request)
        return web.json_response(settings(model_factory()))

    async def connect(request):
        authenticate(request)
        ws = web.WebSocketResponse(heartbeat=15)
        await ws.prepare(request)
        model = model_factory()
        relay = None
        if turn:
            user = f"{int(time.time()) + 86400}:{secrets.token_hex(8)}"
            password = hmac.digest(turn_key.encode(), user.encode(), hashlib.sha1)
            relay = dict(urls=turn, username=user, credential=base64.b64encode(password).decode())
        await ws.send_json(dict(relay=relay, **settings(model)))
        async with aclosing(Link()) as link:
            session = Session(link, model, state_dir, trace)

            @link.pc.on("track")
            def track_added(track):
                session.media[track.id] = track

            try:
                async with asyncio.timeout(30):
                    await link.signal(ws, offer=False)
                await link.run(ws, session.run(), *(session.video(t) for t in session.media.values()))
            except (ConnectionError, MediaStreamError):
                pass
            except Exception as error:
                logging.warning("RTC session failed (%s)", type(error).__name__)
        return ws

    app.router.add_get("/info", info)
    app.router.add_get("/rtc", connect)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--token-file", type=Path, default=Path(os.getenv("FREEDIVE_TOKEN_FILE") or ".state/rtc.token"))
    parser.add_argument("--base-url", default=os.getenv("SKYDIVE_BASE_URL") or "http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=os.getenv("SKYDIVE_MODEL") or "DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--state-dir", type=Path, help="persist task memory here, otherwise keep it in RAM")
    parser.add_argument("--trace", action="store_true", help="save server-side images and requests in --state-dir")
    parser.add_argument("--vision", choices=("pixels", "prepare", "overlap"), default="overlap",
                        help="direct RGB, background CPU patches, or concurrent GPU vision encoding (default: %(default)s)")
    parser.add_argument("--turn", help="client TURN URI, e.g. turn:127.0.0.1:3478?transport=tcp")
    parser.add_argument("--turn-key-file", type=Path, help="TURN REST shared secret, server only")
    args = parser.parse_args()
    if bool(args.turn) != bool(args.turn_key_file):
        parser.error("Supply --turn and --turn-key-file together")
    if args.trace and not args.state_dir:
        parser.error("--trace requires --state-dir")
    if args.state_dir:
        args.state_dir.mkdir(parents=True, exist_ok=True)
    key = os.getenv(os.getenv("SKYDIVE_API_KEY_ENV") or "SKYDIVE_API_KEY")
    app = app_for(args.token_file.read_text().strip(),
                  lambda: SessionModel(args.base_url, args.model, key, vision=args.vision),
                  state_dir=args.state_dir, trace=args.trace, turn=args.turn,
                  turn_key=args.turn_key_file.read_text().strip() if args.turn else None)
    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    os.umask(0o077)
    main()
