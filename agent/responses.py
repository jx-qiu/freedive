"""Small streaming client for the Responses API. No ambient keys or proxies."""

import asyncio
import base64
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
import ipaddress
import json
import math
import re
import ssl
from time import monotonic
from urllib.parse import SplitResult, urlsplit

import httpx
import truststore


class ResponseError(RuntimeError):
    """A request failed. Messages are safe to display without logging provider data."""


def is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.rstrip(".").lower() == "localhost"


def _endpoint(base: str) -> SplitResult:
    if not base.isprintable() or any(c.isspace() or c in "@?#\\" for c in base):
        raise ResponseError("Use a base URL without credentials, query or fragment")
    try:
        url = urlsplit(base.rstrip("/"))
        host = url.hostname
        if not host or "%" in host or url.port == 0:
            raise ValueError
        host.encode("idna").decode("idna")  # urlsplit accepts malformed punycode.
    except ValueError:
        raise ResponseError("Invalid Responses URL") from None
    if url.scheme != "https" and (url.scheme != "http" or not is_loopback(host)):
        raise ResponseError("Responses requires HTTPS except on loopback")
    if not url.path.endswith("/responses"):
        url = url._replace(path=url.path + "/responses")
    return url


def _usage(result: dict) -> dict:
    """Only expose token counts to local telemetry, never arbitrary server fields."""
    usage = result.get("usage")
    if not isinstance(usage, dict):
        return {}
    counts = {}
    for name in ("input_tokens", "output_tokens", "total_tokens"):
        value = usage.get(name)
        if type(value) is int and value >= 0:
            counts[name] = value
    for name, field in (("input_tokens_details", "cached_tokens"), ("output_tokens_details", "reasoning_tokens")):
        details = usage.get(name)
        if isinstance(details, dict) and type(details.get(field)) is int and details[field] >= 0:
            counts[name] = {field: details[field]}
    return counts


async def _events(client: httpx.AsyncClient, url: str, body: dict, diagnostics: dict) -> AsyncIterator[dict]:
    async with client.stream("POST", url, json=body) as response:
        client.cookies.clear()
        if not response.is_success:
            raise ResponseError(f"Responses returned HTTP {response.status_code}")
        # A gateway can expose native phase times. Never log arbitrary headers.
        for timing in response.headers.get("server-timing", "").split(","):
            match = re.fullmatch(r"(prefill|decode)\s*;\s*dur=([0-9]{1,9}(?:\.[0-9]+)?)", timing.strip())
            if match:
                diagnostics[f"server_{match[1]}_ms"] = float(match[2])
        source = response.aiter_lines()
        data = []
        event_type = ""
        async for line in source:
            if line:
                field, _, value = line.partition(":")
                if field == "data":
                    data.append(value.removeprefix(" "))
                elif field == "event":
                    event_type = value.strip()
                continue
            if not data:
                event_type = ""
                continue
            raw = "\n".join(data)
            data.clear()
            if raw.strip() == "[DONE]":
                break
            try:
                event = json.loads(raw)
            except (ValueError, RecursionError):
                raise ResponseError("Malformed Responses stream event") from None
            if not isinstance(event, dict):
                raise ResponseError("Invalid Responses stream event")
            kind = event.setdefault("type", event_type)
            if not isinstance(kind, str) or not kind:
                raise ResponseError("Missing Responses event type")
            event_type = ""
            if kind == "response.completed":
                # Consume the optional [DONE] and HTTP terminator to reuse this connection.
                # Completion still stands if a gateway leaves the event stream open.
                with suppress(TimeoutError, httpx.TransportError):
                    async with asyncio.timeout(0.25):
                        async for _ in source:
                            pass
            yield event
        raise ResponseError("Stream ended before response.completed")


# Bound the diagnostic keys and keep arbitrary provider strings out of metrics.
_EVENT_TYPES = {
    "error", "response.error", "response.created", "response.queued", "response.in_progress",
    "response.completed", "response.failed", "response.incomplete", "response.cancelled",
    *(f"response.{part}.{suffix}" for part in ("output_item", "content_part")
      for suffix in ("added", "done")),
    *(f"response.{part}.{suffix}" for part in ("output_text", "refusal", "reasoning_text",
                                               "reasoning_summary_text", "function_call_arguments")
      for suffix in ("delta", "done")),
}


def _message_text(items) -> str:
    """Only assistant output text is eligible for the command parser."""
    if not isinstance(items, list):
        raise ResponseError("Invalid response output")
    texts = []
    for item in items:
        if not isinstance(item, dict):
            raise ResponseError("Invalid response output item")
        if item.get("type", "message") != "message" or item.get("role", "assistant") != "assistant":
            continue
        if item.get("status", "completed") != "completed" or not isinstance(item.get("content"), list):
            raise ResponseError("Invalid or incomplete assistant message")
        for part in item["content"]:
            match part:
                case {"type": "refusal"}:
                    raise ResponseError("The model refused the request")
                case {"type": "output_text"}:
                    texts.append(_final_text(part.get("text")))
    return "\n".join(texts)


def _final_text(value) -> str:
    if not isinstance(value, str):
        raise ResponseError("Invalid final response text")
    return value


async def _read_ahead(stream):
    """Time model output independently of short waits for desktop acknowledgments."""
    pending = asyncio.Queue(maxsize=64)

    async def receive():
        try:
            async with aclosing(stream):
                async for delta in stream:
                    await pending.put(delta)
        except Exception as error:
            await pending.put(error)
        else:
            await pending.put(None)

    reader = asyncio.create_task(receive())
    try:
        while (item := await pending.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)


class Responses:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 90.0, *,
                 reasoning: str = "none"):
        self.url = _endpoint(base_url)
        self.model = model.strip()
        self.reasoning = reasoning
        if not self.model:
            raise ResponseError("Missing Responses model")
        headers = {"Accept": "text/event-stream"}
        if api_key:
            if len(api_key) > 4096 or not all("!" <= c <= "~" for c in api_key):
                raise ResponseError("Invalid Responses API key")
            headers["Authorization"] = f"Bearer {api_key}"
        if not math.isfinite(timeout) or timeout <= 0:
            raise ResponseError("Timeout must be finite and positive")
        self.timeout = timeout
        self._http = httpx.AsyncClient(
            headers=headers,
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
            trust_env=False, follow_redirects=False, timeout=None,
            limits=httpx.Limits(max_keepalive_connections=1, keepalive_expiry=60),
        )
        self.usage: dict = {}
        self.diagnostics: dict = {}
        self.vllm = False

    async def detect_vllm(self):
        """Only enable server-specific options for a locally advertised vLLM model."""
        if not is_loopback(self.url.hostname):
            return
        try:
            result = await self._http.get(self.url.geturl().removesuffix("/responses") + "/models",
                                          headers={"Accept": "application/json"}, timeout=2)
            self._http.cookies.clear()
            if result.is_success:
                self.vllm = any(isinstance(m, dict) and m.get("id") == self.model and m.get("owned_by") == "vllm"
                                for m in result.json()["data"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass

    async def aclose(self):
        await self._http.aclose()

    def stream(
        self, system: str, prompt: str, images: tuple[bytes, ...] = (), max_output_tokens: int = 512,
        *, pattern: str | None = None, prefix: str = "",
    ) -> AsyncIterator[str]:
        stream = self._stream(system, prompt, images, max_output_tokens, pattern, prefix)
        return _read_ahead(stream) if pattern else stream

    async def _stream(self, system, prompt, images, max_output_tokens, pattern, prefix):
        self.usage = {}
        counts = Counter()
        self.diagnostics = {"event_types": counts, "text_source": "none"}
        streamed = False
        final_parts = []
        final_items = []
        content = []
        if prefix:
            content.append({"type": "input_text", "text": prefix})
        for jpeg in images:
            encoded = base64.b64encode(jpeg).decode("ascii")
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}"})
        content.append({"type": "input_text", "text": prompt})
        body = {
            "model": self.model,
            "reasoning": {"effort": self.reasoning},
            "instructions": system,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": max_output_tokens,
            "store": False,
            "stream": True,
        }
        if self.vllm:
            body.update(tool_choice="none", temperature=0)
            if pattern:
                body["structured_outputs"] = {"regex": pattern}
        start = monotonic()
        deadline = asyncio.get_running_loop().time() + self.timeout
        try:
            async with aclosing(_events(self._http, self.url.geturl(), body, self.diagnostics)) as events:
                while True:
                    # Limit even a stream of keepalives. Never cancel the consumer at yield.
                    async with asyncio.timeout_at(deadline):
                        event = await anext(events)
                    elapsed = round((monotonic() - start) * 1000)
                    self.diagnostics.setdefault("first_event_ms", elapsed)
                    kind = event["type"]
                    counts[kind if kind in _EVENT_TYPES else "other"] += 1
                    result = event.get("response")
                    if isinstance(result, dict) and result.get("usage"):
                        self.usage = _usage(result)
                    match kind:
                        case "response.output_text.delta":
                            delta = event.get("delta")
                            if not isinstance(delta, str):
                                raise ResponseError("Invalid text delta")
                            if delta and (streamed or delta.strip()):
                                streamed = True
                                self.diagnostics["text_source"] = "delta"
                                first = self.diagnostics.setdefault("ttft_ms", elapsed)
                                self.diagnostics["stream_span_ms"] = elapsed - first
                                yield delta
                        case "response.output_text.done" if not streamed:
                            final_parts.append(_final_text(event.get("text", "")))
                        case "response.output_item.done" if not streamed:
                            final_items.append(_message_text([event.get("item")]))
                        case "response.completed":
                            if (
                                not isinstance(result, dict)
                                or result.get("status", "completed") != "completed"
                                or result.get("error")
                            ):
                                raise ResponseError("Invalid Responses completion")
                            # These events describe the same output. Commit one source
                            # only after success, never replay even a partial stream.
                            if not streamed:
                                for source, text in (
                                    ("completed", _message_text(result.get("output", []))),
                                    ("completed", _final_text(result.get("output_text") or "")),
                                    ("output_item.done", "\n".join(final_items)),
                                    ("output_text.done", "\n".join(final_parts)),
                                ):
                                    if text.strip():
                                        self.diagnostics["text_source"] = source
                                        self.diagnostics["ttft_ms"] = elapsed
                                        yield text
                                        break
                            return
                        case "response.refusal.delta" | "response.refusal.done":
                            raise ResponseError("The model refused the request")
                        case "response.incomplete" | "response.cancelled":
                            reason = result.get("incomplete_details") if isinstance(result, dict) else None
                            if isinstance(reason, dict) and reason.get("reason") == "max_output_tokens":
                                raise ResponseError("Incomplete model response (output token limit)")
                            raise ResponseError("Incomplete model response")
                        case "error" | "response.error" | "response.failed":
                            raise ResponseError("Responses provider reported an error")
        except TimeoutError:
            raise ResponseError("Responses request timed out") from None
        except (httpx.HTTPError, httpx.InvalidURL, OSError):
            raise ResponseError("Responses transport failed") from None
