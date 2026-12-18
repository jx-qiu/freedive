"""Host one agent per WebSocket inside the vLLM API process."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
import logging
import os
from pathlib import Path
import secrets

from aiohttp import web
import av

from agent.loop import Agent
from agent.memory import Memory
from agent.trace import RunTrace
from agent.visual import VISION_MODES
from transport.link import PROTOCOL_VERSION, WS_PROTOCOL, Link, receive, run
from transport.media import Frames, unpack
from .screen import RemoteScreen


class SoftwareDecoder:
    """Decode frames for pixel input and scripted fixtures."""

    def __init__(self):
        self.codec = av.CodecContext.create("h264", "r")
        self.codec.thread_count = 1

    def decode(self, data):
        frame, = self.codec.decode(av.Packet(data))
        return frame


class Session:
    def __init__(self, link, state_dir, trace):
        self.link = link
        self.state_dir = state_dir
        self.trace = trace
        self.feeds = {}
        self.workers = []

    def layout(self, data):
        self.screen.layout(data["epoch"], data["displays"])
        self.feeds = {display: Frames() for display in self.screen.displays}
        self.workers = [asyncio.create_task(self.decode(feed)) for feed in self.feeds.values()]

    async def clear_video(self):
        self.feeds.clear()
        for worker in self.workers:
            worker.cancel()
        await asyncio.gather(*self.workers, return_exceptions=True)
        self.workers.clear()

    async def decode(self, feed):
        # Each display's decoder and CUDA stream belong to one thread. A
        # cancelled asyncio call can still be using the decoder on that thread.
        loop = asyncio.get_running_loop()
        worker = ThreadPoolExecutor(1, thread_name_prefix="freedive-video")
        factory = self.model.video_decoder or SoftwareDecoder
        decoder = None

        def decode(data):
            nonlocal decoder
            if decoder is None:
                decoder = factory()
            return decoder.decode(data)

        def close():
            nonlocal decoder
            decoder = None

        try:
            while True:
                meta, data = await feed.queue.get()
                frame = await loop.run_in_executor(worker, decode, data)
                self.screen.video(meta, frame)
        except Exception as error:
            logging.warning("Display decode failed (%s)", type(error).__name__)
            self.screen.stop(f"Video decode failed ({type(error).__name__})")
        finally:
            worker.submit(close)
            await asyncio.to_thread(worker.shutdown)

    def send(self, msg):
        # Input can precede the turn metrics, which wait for executor receipts.
        if msg["op"] == "input":
            msg["turn"] = self.agent.next_turn
        elif msg["op"] == "pause":
            msg.update(canResume=not self.agent.idle, turn=self.agent.next_turn - 1)
        self.link.send(msg)

    async def controls(self):
        screen = self.screen
        while True:
            msg = await receive(self.link.ws)
            if isinstance(msg, bytes):
                meta, data = unpack(msg)
                if meta["epoch"] == screen.epoch and meta["display"] in self.feeds:
                    self.feeds[meta["display"]].push(meta, data)
                continue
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
                    self.agent.flush_metrics()
                elif msg["op"] == "paused":
                    screen.suspend(msg.get("reason"))
                    if self.model.vision and self.model.vision.speculative:
                        self.model.vision.finish(None)
                    await self.clear_video()

    async def run(self, model_factory, default_vision):
        start = await receive(self.link.ws)
        if start["op"] != "start" or not start["goal"]:
            raise ValueError("Missing initial instruction")
        mode = start.get("vision") or default_vision
        if mode not in VISION_MODES:
            raise ValueError("Unknown visual input mode")
        self.model = model_factory(mode)
        vision = self.model.vision
        self.screen = RemoteScreen(self.send, execute=start["execute"], fixture=start.get("fixture", False),
                                   on_frame=vision.offer if vision and vision.speculative else None)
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
            self.layout(start)
            try:
                await run(self.controls(), self.agent.run(timeout=start.get("timeout"), interactive=True),
                          self.link.write())
            finally:
                self.screen.stop("WebSocket session ended")
                await self.clear_video()
                if vision:
                    await vision.clear()
                if self.model.trace:
                    self.model.trace.flush_metrics(self.agent.metrics)


def app_for(model_factory, *, vision="demand", state_dir=None, trace=False):
    if vision not in VISION_MODES:
        raise ValueError(f"FREEDIVE_VISION must be one of {', '.join(VISION_MODES)}")
    if trace and not state_dir:
        raise ValueError("FREEDIVE_TRACE requires FREEDIVE_STATE_DIR")
    app = web.Application()
    settings = dict(model=model_factory(vision).model, trace=trace, persistent=bool(state_dir))
    active = set()

    async def shutdown(app):
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)

    async def connect(request):
        # The native client never supplies Origin. Keep arbitrary web pages
        # from opening agent sessions through a colleague's browser.
        if "Origin" in request.headers:
            raise web.HTTPForbidden()
        if request.headers.get("Sec-WebSocket-Protocol") != WS_PROTOCOL:
            raise web.HTTPConflict(headers={"X-Freedive-Protocol": str(PROTOCOL_VERSION)})
        ws = web.WebSocketResponse(protocols=(WS_PROTOCOL,), heartbeat=3, compress=False, max_msg_size=32 << 20)
        await ws.prepare(request)
        handler = asyncio.current_task()
        active.add(handler)
        try:
            await ws.send_json(settings)
            await Session(Link(ws), state_dir, trace).run(model_factory, vision)
        except ConnectionError:
            pass
        except Exception as error:
            logging.warning("WebSocket session failed (%s)", type(error).__name__)
        finally:
            active.discard(handler)
        return ws

    app.on_shutdown.append(shutdown)
    app.router.add_get("/", connect)
    return app


@asynccontextmanager
async def serve(model_factory, *, default_vision="demand"):
    """Bind only the agent socket to the selected interface, independently of vLLM."""
    host = os.getenv("FREEDIVE_HOST") or "127.0.0.1"
    port = int(os.getenv("FREEDIVE_PORT", "80"))
    if not 0 <= port <= 65535:
        raise ValueError("Invalid FREEDIVE_PORT")
    trace = os.getenv("FREEDIVE_TRACE", "0")
    if trace not in ("0", "1"):
        raise ValueError("FREEDIVE_TRACE must be 0 or 1")
    state = os.getenv("FREEDIVE_STATE_DIR")
    state_dir = Path(state) if state else None
    app = app_for(model_factory, vision=os.getenv("FREEDIVE_VISION") or default_vision,
                  state_dir=state_dir, trace=trace == "1")
    if state_dir:
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
    try:
        await runner.setup()
        await web.TCPSite(runner, host, port).start()
        yield runner
    finally:
        await runner.cleanup()
