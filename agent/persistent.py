"""One native vLLM action stream per instruction, with bounded window rotation."""
import asyncio
import base64
import copy
import json
from time import monotonic

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .responses import ResponseError, Responses, _read_ahead, is_loopback


class SessionModel(Responses):
    """Ordinary Responses calls still handle independent checks and summaries."""

    def __init__(self, *args, watermark=.80, **kwargs):
        super().__init__(*args, **kwargs)
        if not is_loopback(self.url.hostname) or self.reasoning != "none":
            raise ValueError("Session mode requires a forwarded loopback endpoint and --reasoning none")
        if not 0 < watermark < 1:
            raise ValueError("Compaction watermark must be between zero and one")
        self.watermark = watermark
        self.socket_url = self.url._replace(
            scheme="ws" if self.url.scheme == "http" else "wss",
            path=self.url.path.removesuffix("/responses") + "/skydive",
        ).geturl()


class WindowFull(RuntimeError):
    """The gateway declined the entire update before generating any tokens."""


class ActionSession:
    def __init__(self, model, memory, summary_rules):
        self.model = model
        self.memory = memory
        self.summary_rules = summary_rules
        self.ws = None
        self.previous = ()
        self.used = 0
        self.cursor = 0
        self.rollover = None
        self.usage = {}
        self.diagnostics = {}

    async def release(self):
        if self.ws:
            ws, self.ws = self.ws, None
            await ws.close()
        self.previous = ()
        self.used = 0

    async def aclose(self):
        if self.rollover:
            self.rollover.cancel()
            await asyncio.gather(self.rollover, return_exceptions=True)
        await self.release()

    async def _checkpoint(self, summaries):
        # Share the pooled transport, isolate per-request usage and diagnostics.
        auxiliary = copy.copy(self.model)

        async def summarize(history):
            start = monotonic()
            stream = auxiliary.stream(self.summary_rules, history, max_output_tokens=2048)
            try:
                result = "".join([part async for part in stream])
            finally:
                summaries.append(dict(elapsed_ms=round((monotonic() - start) * 1000),
                                      usage=auxiliary.usage, **auxiliary.diagnostics))
            return result

        return await self.memory.prepare_rollover(summarize)

    async def boundary(self, summaries, *, full=False):
        """Run at most one summarizer. Single-slot engines must first release KV."""
        if self.rollover is None and (full or self.used and self.used >= self.limit * self.model.watermark):
            if self.slots < 2:
                await self.release()
                full = True
            self.rollover = asyncio.create_task(self._checkpoint(summaries))
            await asyncio.sleep(0)
        if self.rollover and (full or self.rollover.done()):
            await self.release()
            checkpoint = await self.rollover
            self.rollover = None
            if not self.memory.publish(*checkpoint):
                raise ResponseError("Instruction changed during compaction")
            return True
        return False

    async def _open(self):
        auth = self.model._http.headers.get("Authorization")
        self.ws = await connect(self.model.socket_url, proxy=None, compression=None,
                                additional_headers={"Authorization": auth} if auth else {},
                                open_timeout=6, close_timeout=1)
        info = json.loads(await self.ws.recv())
        if info.get("type") != "ready" or info.get("version") != 1:
            raise ResponseError("Unsupported Skydive gateway")
        self.limit, self.slots = info["limit"], info["slots"]

    def stream(self, system, prompt, images, identities):
        return _read_ahead(self._stream(system, prompt, images, identities))

    async def _stream(self, system, prompt, images, identities):
        self.usage = {}
        self.diagnostics = {"backend": "session", "text_source": "none"}
        start = monotonic()
        try:
            async with asyncio.timeout(self.model.timeout):
                if self.ws is None:
                    await self._open()
                fresh = not self.used
                prefix = self.memory.context() if fresh else self.memory.since(self.cursor)
                cursor = self.memory.cursor()
                # Only reuse a live image in the same slot, with the same source,
                # geometry and bytes. Recalled historical images are always sent.
                current = tuple(zip(identities, images))
                payload = []
                for index, jpeg in enumerate(images):
                    same = index < min(len(current), len(self.previous)) and current[index] == self.previous[index]
                    payload.append(None if same else base64.b64encode(jpeg).decode("ascii"))
                self.diagnostics.update(context_limit=self.limit, context_before=self.used,
                                        prefix_bytes=len(prefix.encode()), images_sent=len(images) - payload.count(None),
                                        jpeg_bytes_sent=sum(len(b) for b, item in zip(images, payload) if item),
                                        text_bytes=len((prefix + prompt).encode()))
                await self.ws.send(json.dumps(dict(model=self.model.model, system=system if fresh else None,
                                                   prefix=prefix, prompt=prompt, images=payload), ensure_ascii=False))
                while True:
                    event = json.loads(await self.ws.recv())
                    elapsed = round((monotonic() - start) * 1000)
                    self.diagnostics.setdefault("first_event_ms", elapsed)
                    if event["type"] == "delta":
                        first = self.diagnostics.setdefault("ttft_ms", elapsed)
                        self.diagnostics.update(text_source="delta", stream_span_ms=elapsed - first)
                        yield event["text"]
                    elif event["type"] == "end":
                        self.used = event["context_tokens"]
                        self.previous, self.cursor = current, cursor
                        self.usage = {key: event[key] for key in ("input_tokens", "output_tokens")}
                        self.diagnostics.update(context_tokens=self.used, render_ms=event["render_ms"])
                        return
                    elif event["type"] == "full" and "ttft_ms" not in self.diagnostics:
                        if fresh:
                            raise ResponseError("Initial observation exceeds the model context")
                        raise WindowFull()
                    else:
                        raise ResponseError("Unexpected gateway event")
        except (TimeoutError, OSError, WebSocketException, ValueError, KeyError) as error:
            raise ResponseError("Persistent inference failed. Check /v1/skydive and the vLLM gateway log "
                                f"({type(error).__name__})") from None
