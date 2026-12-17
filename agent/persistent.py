"""Persistent vLLM inference. Each context window owns one gateway connection."""
import asyncio
import base64
from contextlib import aclosing
import ipaddress
import json
from time import monotonic
from urllib.parse import urlsplit

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .vision import RGB
from .visual import VisualPipeline


class GatewayError(RuntimeError):
    """Safe to report without exposing server messages or credentials."""


class WindowFull(RuntimeError):
    """The gateway declined the entire update before generating any tokens."""


def _endpoint(base):
    url = urlsplit(base.rstrip("/"))
    scheme = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}.get(url.scheme)
    host = url.hostname
    if (not scheme or not host or url.port == 0 or not base.isprintable()
            or any(c.isspace() or c in "@?#%\\" for c in base)):
        raise ValueError("Expected a loopback gateway URL without credentials, query or fragment")
    if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError("Forward the vLLM gateway to loopback")
    path = url.path.removesuffix("/responses").removesuffix("/skydive")
    if not path.endswith("/v1"):
        raise ValueError("Expected a gateway URL ending in /v1 or /v1/skydive")
    return url._replace(scheme=scheme, path=path + "/skydive")


class SessionModel:
    """Connection settings shared by independent inference windows."""

    trace = None
    vision = None

    def __init__(self, base_url, model, api_key=None, *, watermark=.80, timeout=90, vision=None):
        self.url = _endpoint(base_url)
        self.model = model.strip()
        if not self.model:
            raise ValueError("Missing model name")
        if api_key and (len(api_key) > 4096 or not all("!" <= c <= "~" for c in api_key)):
            raise ValueError("Invalid API key")
        if not 0 < watermark < 1:
            raise ValueError("Compaction watermark must be between zero and one")
        self.headers = {"Authorization": "Bearer " + api_key} if api_key else {}
        self.watermark = watermark
        self.timeout = timeout
        if vision:
            self.vision = VisualPipeline(self, vision)

    def window(self):
        return InferenceWindow(self)

    async def complete(self, system, prompt, *, metrics):
        """Use a fresh text stream for each plan or summary."""
        async with aclosing(self.window()) as window:
            start = monotonic()
            record = {}
            try:
                stream = window.stream(system, prompt, (), prefix="")
                result = "".join([part async for part in stream])
                record["status"] = "ok"
                return result.strip()
            except Exception as error:
                record.update(status="failed", error=type(error).__name__)
                raise
            finally:
                record.update(elapsed_ms=round((monotonic() - start) * 1000),
                              usage=window.usage, **window.diagnostics)
                metrics.append(record)


class InferenceWindow:
    def __init__(self, model):
        self.model = model
        self.ws = None
        self.reader = None
        self.previous = ()
        self.previous_trace = None
        self.used = 0
        self.usage = {}
        self.diagnostics = {}

    async def aclose(self):
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
            self.reader = None
        if self.ws:
            ws, self.ws = self.ws, None
            await ws.close()
        self.previous = ()
        self.used = 0

    async def _open(self):
        self.ws = await connect(self.model.url.geturl(), proxy=None, compression=None,
                                additional_headers=self.model.headers, open_timeout=6, close_timeout=1)
        info = json.loads(await self.ws.recv())
        if info.get("type") != "ready" or info.get("version") != 1:
            raise GatewayError("Unsupported freedive gateway")
        self.limit, self.slots = info["limit"], info["slots"]

    async def stream(self, system, prompt, images, *, prefix, identities=()):
        """The window owns the reader. A paused consumer can leave it draining to EOS."""
        pending = asyncio.Queue(maxsize=64)
        discard = False

        async def receive():
            try:
                async with aclosing(self._stream(system, prompt, images, prefix, identities)) as stream:
                    async for delta in stream:
                        if not discard:
                            await pending.put(delta)
            finally:
                if not discard:
                    await pending.put(None)

        self.reader = asyncio.create_task(receive())
        try:
            while (delta := await pending.get()) is not None:
                yield delta
            await self.reader
            self.reader = None
        finally:
            # A pause cancels dispatch immediately, including partial lines. Let the
            # reader reach the gateway's next append boundary without backpressure.
            discard = True
            if pending.full():
                pending.get_nowait()

    async def resume(self):
        """Drain any interrupted response and probe the socket before sending new input."""
        try:
            if self.reader:
                await asyncio.shield(self.reader)
                self.reader = None
            self.previous = ()  # Always send complete images after resuming.
            if self.ws:
                async with asyncio.timeout(6):
                    pong = await self.ws.ping()
                    await pong
            return True
        except (GatewayError, WindowFull, OSError, WebSocketException, TimeoutError):
            # This is the only automatic reconnect point. No new observation
            # has been sent, so restoring from memory cannot replay a request.
            await self.aclose()
            return False

    async def _stream(self, system, prompt, images, prefix, identities):
        self.usage = {}
        self.diagnostics = {"backend": "session", "text_source": "none", "event_types": {}}
        request = None
        visual = self.model.vision if images and isinstance(images[0], RGB) else None
        first_token = None
        status = "failed"
        start = monotonic()
        try:
            async with asyncio.timeout(self.model.timeout):
                fresh = not self.used
                # Only reuse a live image in the same slot, with the same source,
                # geometry and bytes. Recalled historical images are always sent.
                current = tuple(zip(identities, images))
                selected = []
                for index, image in enumerate(images):
                    same = index < min(len(current), len(self.previous)) and current[index] == self.previous[index]
                    selected.append(None if same else image)
                if visual:
                    payload = [image.digest if image is not None else None for image in selected]
                else:
                    payload = [base64.b64encode(b).decode("ascii") if b is not None else None for b in selected]
                message = dict(model=self.model.model, system=system if fresh else None,
                               prefix=prefix, prompt=prompt, images=payload)
                if self.model.trace:
                    request = self.model.trace.start(message, images, None if fresh else self.previous_trace)
                    self.previous_trace = request.path.name
                    self.diagnostics["trace"] = str(request.path)
                if self.ws is None:
                    await self._open()
                if visual and any(selected):
                    message["vision"] = await visual.select(selected, self.diagnostics)
                elif visual:
                    self.diagnostics.update(vision_path="unchanged", rgb_bytes_sent=0)
                self.diagnostics.update(context_limit=self.limit, context_before=self.used,
                                        prefix_bytes=len(prefix.encode()), images_sent=len(images) - payload.count(None),
                                        jpeg_bytes_sent=sum(len(b) for b in selected if isinstance(b, bytes)),
                                        text_bytes=len((prefix + prompt).encode()))
                await self.ws.send(json.dumps(message, ensure_ascii=False))
                if visual:
                    visual.begin(images)
                while True:
                    event = json.loads(await self.ws.recv())
                    if event["type"] in {"delta", "end", "full"}:
                        counts = self.diagnostics["event_types"]
                        counts[event["type"]] = counts.get(event["type"], 0) + 1
                    elapsed = round((monotonic() - start) * 1000)
                    self.diagnostics.setdefault("first_event_ms", elapsed)
                    if event["type"] == "delta":
                        if first_token is None:
                            first_token = monotonic()
                            if visual:
                                visual.consumed()
                        if request:
                            request.output.append(event["text"])
                        first = self.diagnostics.setdefault("ttft_ms", elapsed)
                        self.diagnostics.update(text_source="delta", stream_span_ms=elapsed - first)
                        yield event["text"]
                    elif event["type"] == "end":
                        self.used = event["context_tokens"]
                        self.previous = current
                        self.usage = {key: event[key] for key in ("input_tokens", "output_tokens")}
                        self.diagnostics.update(context_tokens=self.used, render_ms=event["render_ms"])
                        status = "ok"
                        return
                    elif event["type"] == "full" and "ttft_ms" not in self.diagnostics:
                        status = "full"
                        if fresh:
                            raise GatewayError("Initial observation exceeds the model context")
                        raise WindowFull()
                    else:
                        raise GatewayError("Unexpected gateway event")
        except (asyncio.CancelledError, GeneratorExit):
            status = "interrupted"
            raise
        except TimeoutError:
            phase = "Model gateway connection" if self.ws is None else "Model response"
            raise GatewayError(f"{phase} timed out after {monotonic() - start:.1f}s") from None
        except (OSError, WebSocketException, ValueError, KeyError) as error:
            raise GatewayError("Persistent inference failed. Check /v1/skydive and the vLLM gateway log "
                                f"({type(error).__name__})") from None
        finally:
            if visual:
                visual.finish(first_token)
            if request:
                await request.finish(status)


class ActionSession:
    """Append new observations to a live window and publish summaries between batches."""

    def __init__(self, model, memory, summary_rules):
        self.model = model
        self.memory = memory
        self.summary_rules = summary_rules
        self.window = model.window()
        self.cursor = 0
        self.rollover = None
        self.interrupted = False
        self.new_goal = False

    async def instruct(self, text):
        # A checkpoint is tied to the goal it summarized. Commit finished work
        # or let the next boundary summarize the new goal with the same history.
        if self.rollover and self.rollover.done():
            await self.boundary([])
        else:
            await self._cancel_rollover()
        self.memory.instruct(text)
        self.new_goal = True

    async def resume(self, *, interrupted=True):
        self.interrupted = interrupted
        retained = await self.window.resume()
        if self.model.vision:
            await self.model.vision.clear()
        return retained

    def stream(self, system, prompt, images, identities):
        if self.window.used:
            prefix = self.memory.since(self.cursor, interrupted=self.interrupted)
            if self.new_goal:
                prefix += f"Goal: {self.memory.goal}\n"
        else:
            prefix = self.memory.context()
        self.interrupted = self.new_goal = False
        # Commands can be dispatched before the model finishes generating.
        self.cursor = self.memory.cursor()
        return self.window.stream(system, prompt, images, prefix=prefix, identities=identities)

    async def plan(self, system, prompt, *, metrics):
        """Reserve a separate slot for the optional plan when possible."""
        if self.window.used:
            if self.window.slots < 2:
                await self.window.aclose()
            elif self.window.slots == 2 and self.rollover:
                await asyncio.shield(self.rollover)
        return await self.model.complete(system, prompt, metrics=metrics)

    async def _cancel_rollover(self):
        if self.rollover:
            self.rollover.cancel()
            await asyncio.gather(self.rollover, return_exceptions=True)
            self.rollover = None

    async def aclose(self):
        await self._cancel_rollover()
        await self.window.aclose()

    async def _checkpoint(self, summaries):
        async def summarize(history):
            return await self.model.complete(self.summary_rules, history, metrics=summaries)

        return await self.memory.prepare_rollover(summarize)

    async def boundary(self, summaries, *, full=False):
        """Run at most one summarizer. Single-slot engines must first release KV."""
        w = self.window
        if self.rollover is None and (full or w.used and w.used >= w.limit * self.model.watermark):
            if w.slots < 2:
                await w.aclose()
                full = True
            self.rollover = asyncio.create_task(self._checkpoint(summaries))
            await asyncio.sleep(0)
        if self.rollover and (full or self.rollover.done()):
            await w.aclose()
            checkpoint = await asyncio.shield(self.rollover)
            self.rollover = None
            if not self.memory.publish(*checkpoint):
                raise GatewayError("Instruction changed during compaction")
            return True
        return False
