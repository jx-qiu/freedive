"""Small streaming client for the Responses API. No ambient keys or proxies."""

import asyncio
import base64
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
import ipaddress
import json
import math
import os
from urllib.parse import SplitResult, urlsplit


class ResponseError(RuntimeError):
    """A request failed. Messages are safe to display without logging provider data."""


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
    if url.scheme != "https":
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = host.rstrip(".") == "localhost"
        if url.scheme != "http" or not local:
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


async def _curl_lines(url, key, body):
    """Use the system TLS stack. Pass the header by pipe, never argv or disk."""
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(write_fd, "wb") as pipe:
            pipe.write(f"Authorization: Bearer {key}\n".encode())
        proc = await asyncio.create_subprocess_exec(
            "/usr/bin/curl", "-q", "--silent", "--globoff", "--no-buffer", "--noproxy", "*",
            "--include", "--header", f"@/dev/fd/{read_fd}",
            "--header", "Content-Type: application/json", "--header", "Accept: text/event-stream",
            "--header", "Expect:", "--data-binary", "@-", url,
            pass_fds=(read_fd,), env={}, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, limit=8 << 20,
        )
    finally:
        os.close(read_fd)
    try:
        proc.stdin.write(json.dumps(body).encode())
        await proc.stdin.drain()
        proc.stdin.close()
        status = (await proc.stdout.readline()).split()
        if not status:
            raise ResponseError(f"System curl failed (exit {await proc.wait()})")
        if len(status) < 2 or not status[1].isdigit():
            raise ResponseError("Invalid HTTP status")
        code = int(status[1])
        if not 200 <= code < 300:
            raise ResponseError(f"Responses returned HTTP {code}")
        while (await proc.stdout.readline()).strip():
            pass
        async for line in proc.stdout:
            yield line.decode("utf-8").rstrip("\r\n")
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
        await proc.communicate()


async def _events(source) -> AsyncIterator[dict]:
    async with aclosing(source):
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
            yield event
        raise ResponseError("Stream ended before response.completed")


class Responses:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 90.0, *,
                 reasoning: str = "none"):
        self.url = _endpoint(base_url)
        self.model = model.strip()
        self.reasoning = reasoning
        if not self.model:
            raise ResponseError("Missing Responses model")
        if not api_key or len(api_key) > 4096 or not all("!" <= c <= "~" for c in api_key):
            raise ResponseError("Missing or invalid Responses API key")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ResponseError("Timeout must be finite and positive")
        self.timeout = timeout
        self._key = api_key
        self.usage: dict = {}

    async def stream(
        self, system: str, prompt: str, images: tuple[bytes, ...] = (), max_output_tokens: int = 512
    ) -> AsyncIterator[str]:
        content = [{"type": "input_text", "text": prompt}]
        for jpeg in images:
            encoded = base64.b64encode(jpeg).decode("ascii")
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}"})
        body = {
            "model": self.model,
            "reasoning": {"effort": self.reasoning},
            "instructions": system,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": max_output_tokens,
            "store": False,
            "stream": True,
        }
        deadline = asyncio.get_running_loop().time() + self.timeout
        try:
            source = _curl_lines(self.url.geturl(), self._key, body)
            async with aclosing(_events(source)) as events:
                while True:
                    # Limit even a stream of keepalives. Never cancel the consumer at yield.
                    async with asyncio.timeout_at(deadline):
                        event = await anext(events)
                    match event["type"]:
                        case "response.output_text.delta":
                            delta = event.get("delta")
                            if not isinstance(delta, str):
                                raise ResponseError("Invalid text delta")
                            if delta:
                                yield delta
                        case "response.completed":
                            result = event.get("response")
                            if (
                                not isinstance(result, dict)
                                or result.get("status", "completed") != "completed"
                                or result.get("error")
                            ):
                                raise ResponseError("Invalid Responses completion")
                            self.usage = _usage(result)
                            return
                        case "response.refusal.delta" | "response.refusal.done":
                            raise ResponseError("The model refused the request")
                        case "response.incomplete" | "response.cancelled":
                            result = event.get("response")
                            reason = result.get("incomplete_details") if isinstance(result, dict) else None
                            if isinstance(reason, dict) and reason.get("reason") == "max_output_tokens":
                                raise ResponseError("Incomplete model response (output token limit)")
                            raise ResponseError("Incomplete model response")
                        case "error" | "response.error" | "response.failed":
                            raise ResponseError("Responses provider reported an error")
        except TimeoutError:
            raise ResponseError("Responses request timed out") from None
        except OSError:
            raise ResponseError("Responses transport failed") from None
