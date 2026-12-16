"""Exercise the production curl transport with a local streaming endpoint."""
import asyncio
from contextlib import aclosing
import json
import unittest
from unittest.mock import patch

from agent.responses import ResponseError, Responses


BASE = "https://gateway.invalid/v1/"
KEY = "secret-test-key"
DONE = 'data: {"type":"response.completed","response":{"usage":{"input_tokens":8}}}\n\n'
DELTA = 'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'


def sse(kind, **fields):
    return "data: " + json.dumps({"type": kind, **fields}) + "\n\n"


def message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


async def read(client, *args, **kwargs):
    return [t async for t in client.stream("rules", "input", *args, **kwargs)]


class ResponsesTests(unittest.IsolatedAsyncioTestCase):
    async def endpoint(self, *, stall=False, **options):
        self.requests = []
        self.payload = DELTA + DONE
        self.status = 200
        self.disconnected = asyncio.Event()

        async def respond(reader, writer):
            try:
                headers = (await reader.readuntil(b"\r\n\r\n")).decode().splitlines()
                size = next(int(h.split(":")[1]) for h in headers if h.lower().startswith("content-length:"))
                self.requests.append((headers, json.loads(await reader.readexactly(size))))
                writer.write(f"HTTP/1.1 {self.status} Test\r\nContent-Type: text/event-stream\r\n".encode())
                if self.status == 307:
                    writer.write(b"Location: /unexpected\r\n")
                writer.write(b"\r\n" + (DELTA if stall else self.payload).encode())
                await writer.drain()
                if stall:
                    await reader.read()
            finally:
                writer.close()
                await writer.wait_closed()
                self.disconnected.set()

        server = await self.enterAsyncContext(await asyncio.start_server(respond, "127.0.0.1", 0))
        port = server.sockets[0].getsockname()[1]
        return Responses(f"http://127.0.0.1:{port}/v1", "test-model", KEY, **options)

    async def test_multimodal_request_and_stream(self):
        client = await self.endpoint()
        self.payload = (
            ': heartbeat\r\n\r\ndata: {"type":"response.created"}\r\n\r\n'
            'event: response.output_text.delta\r\ndata: {\r\ndata: "delta":"你好"}\r\n\r\n'
            + DELTA + DONE + "data: [DONE]\n\n"
        )
        self.assertEqual(await read(client, (b"\xff\xd8\xff", b"crop"), 64), ["你好", "ok"])
        self.assertEqual(client.usage, {"input_tokens": 8})
        (headers, body), = self.requests
        self.assertEqual(headers[0], "POST /v1/responses HTTP/1.1")
        self.assertIn(f"Authorization: Bearer {KEY}", headers)
        self.assertIn("Accept: text/event-stream", headers)
        self.assertNotIn(KEY, json.dumps(body))
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["reasoning"], {"effort": "none"})
        self.assertTrue(body["stream"])
        self.assertFalse(body["store"])
        self.assertEqual(body["instructions"], "rules")
        self.assertEqual(body["max_output_tokens"], 64)
        self.assertEqual(body["input"], [{"role": "user", "content": [
            {"type": "input_text", "text": "input"},
            {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/"},
            {"type": "input_image", "image_url": "data:image/jpeg;base64,Y3JvcA=="},
        ]}])

    async def test_native_adaptive_effort_for_images_and_text(self):
        client = await self.endpoint(reasoning="adaptive")
        for images in ((b"image",), ()):
            await read(client, images)
            _, body = self.requests[-1]
            self.assertEqual(body["reasoning"], {"effort": "adaptive"})
            self.assertEqual(len(body["input"][0]["content"]), 1 + len(images))
            self.assertEqual(body["max_output_tokens"], 512)

    async def test_explicit_output_limit(self):
        client = await self.endpoint()
        data = {"type": "response.incomplete", "response": {
            "incomplete_details": {"reason": "max_output_tokens"}, "message": KEY}}
        self.payload = "data: " + json.dumps(data) + "\n\n"
        with self.assertRaisesRegex(ResponseError, "output token limit") as caught:
            await read(client)
        self.assertNotIn(KEY, str(caught.exception))

    def test_explicit_endpoint_and_loopback(self):
        self.assertEqual(Responses(BASE, "model", KEY).url.geturl(), BASE + "responses")
        for host in ("127.0.0.1", "localhost", "[::1]"):
            base = f"http://{host}:8000/custom/v1/responses"
            self.assertEqual(Responses(base + "/", "model", KEY).url.geturl(), base)

    def test_rejects_ambiguous_or_insecure_configuration(self):
        for url in (
            "http://gateway.invalid", "http://localhost.evil.invalid/v1",
            "http://127.0.0.1@evil.invalid/v1", "https://user:pw@host.invalid/v1",
            "https://gateway.invalid/v1?key=" + KEY, "https://gateway.invalid/#" + KEY,
            "file:///tmp/api", "http://", "v1/responses", "https://localhost:bad",
            "https://xn--/v1", "https://gateway.invalid:65536/v1", "https://example.org:0",
        ):
            with self.subTest(url=url), self.assertRaises(ResponseError) as caught:
                Responses(url, "model", KEY)
            self.assertNotIn(KEY, str(caught.exception))
        for key in ("", KEY + "\r\nHeader: bad"):
            with self.assertRaises(ResponseError):
                Responses(BASE, "model", key)
        for timeout in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ResponseError):
                Responses(BASE, "model", KEY, timeout)

    async def test_fallback_uses_one_final_source_after_success(self):
        client = await self.endpoint()
        text = 'click 12 20'
        part = sse("response.output_text.done", text=text)
        item = sse("response.output_item.done", item=message(text))
        final = sse("response.completed", response={"output": [
            {"type": "reasoning", "content": [{"type": "output_text", "text": KEY}]},
            message(KEY) | {"role": "user"}, message(text),
        ]})
        for source, events in (
            ("completed", final),
            ("completed", sse("response.output_text.done") + final),
            ("completed", part + item + final),
            ("completed", sse("response.completed", response={"output_text": text})),
            ("output_item.done", part + item + DONE),
            ("output_text.done", sse("response.output_text.delta", delta=" \n") + part + DONE),
            ("delta", sse("response.output_text.delta", delta=text) + part + item + final),
        ):
            with self.subTest(source=source):
                self.payload = events
                self.assertEqual(await read(client), [text])
                self.assertEqual(client.diagnostics["text_source"], source)
        self.payload = DELTA + part + final
        self.assertEqual(await read(client), ["ok"])

    async def test_fallback_never_flushes_on_failure_or_refusal(self):
        client = await self.endpoint()
        refusal = message("click 1 2")
        refusal["content"].append({"type": "refusal", "refusal": KEY})
        for suffix in ("", "data: [DONE]\n\n", sse("response.failed"),
                       sse("response.incomplete"), sse("response.cancelled"),
                       sse("response.completed", response={"output": [message("click 1 2") | {"status": "incomplete"}]}),
                       sse("response.completed", response={"output": [refusal]})):
            self.payload = sse("response.output_text.done", text="click 1 2") + suffix
            with self.subTest(suffix=suffix), self.assertRaises(ResponseError):
                async for _ in client.stream("rules", "input"):
                    self.fail("An unconfirmed action was emitted")

    async def test_diagnostics_for_empty_and_failed_responses(self):
        client = await self.endpoint()
        self.payload = sse("response.created") + sse(KEY) + sse("response.completed", response={
            "usage": {"output_tokens": 0, "extra": KEY}, "output": []})
        self.assertEqual(await read(client), [])
        first = client.diagnostics
        self.assertEqual(first["event_types"], {"response.created": 1, "response.completed": 1, "other": 1})
        self.assertEqual(first["text_source"], "none")
        self.assertEqual(client.usage, {"output_tokens": 0})
        self.payload = DELTA * 2 + sse("response.incomplete", response={"usage": {"output_tokens": 2}})
        with self.assertRaises(ResponseError):
            await read(client)
        self.assertEqual(client.usage, {"output_tokens": 2})
        self.assertEqual(client.diagnostics["event_types"], {"response.output_text.delta": 2, "response.incomplete": 1})
        self.assertEqual(first["text_source"], "none")

    async def test_usage_only_includes_current_request_counts(self):
        client = await self.endpoint()
        event = {"type": "response.completed", "response": {"usage": {
            "input_tokens": 20, "input_tokens_details": {"cached_tokens": 10, "extra": KEY},
            "output_tokens": KEY, "error": KEY,
        }}}
        self.payload = DELTA + "data: " + json.dumps(event) + "\n\n"
        await read(client)
        self.assertEqual(client.usage, {
            "input_tokens": 20, "input_tokens_details": {"cached_tokens": 10},
        })
        self.payload = DELTA
        with self.assertRaises(ResponseError):
            await read(client)
        self.assertEqual(client.usage, {})
        self.payload = DELTA + DONE
        await read(client)
        self.assertEqual(client.usage, {"input_tokens": 8})

    async def test_http_errors_and_redirects_do_not_leak_secrets(self):
        client = await self.endpoint()
        self.payload = KEY
        for code in (307, 401, 429, 500):
            self.status = code
            self.requests.clear()
            with self.assertRaisesRegex(ResponseError, str(code)) as caught:
                await read(client)
            self.assertNotIn(KEY, str(caught.exception))
            self.assertEqual(len(self.requests), 1)

    async def test_truncation_malformed_and_failure_events(self):
        client = await self.endpoint()
        for suffix in (
            "", "data: [DONE]\n\n", "data: {truncated", "data: bad json\n\n",
            "data: []\n\n", 'data: {"type":"response.output_text.delta","delta":null}\n\n',
            'data: {"type":"response.completed","response":{"status":"incomplete"}}\n\n',
            *(f'data: {json.dumps({"type": k, "message": KEY})}\n\n' for k in (
                "error", "response.failed", "response.incomplete", "response.cancelled",
                "response.refusal.delta", "response.refusal.done",
            )),
        ):
            self.payload = DELTA + suffix
            with self.subTest(suffix=suffix), self.assertRaises(ResponseError) as caught:
                await read(client)
            self.assertEqual(client.usage, {})
            self.assertNotIn(KEY, str(caught.exception))

    async def test_transport_errors_are_sanitized(self):
        with patch("asyncio.create_subprocess_exec", side_effect=OSError(KEY)) as launch:
            with self.assertRaisesRegex(ResponseError, "transport failed") as caught:
                await read(Responses(BASE, "model", KEY))
        self.assertNotIn(KEY, str(caught.exception))
        self.assertNotIn(KEY, repr(launch.call_args))
        self.assertEqual(launch.call_args.kwargs["env"], {})
        self.assertIn("--noproxy", launch.call_args.args)

    async def test_timeout_closes_stream(self):
        client = await self.endpoint(stall=True, timeout=0.5)
        with self.assertRaisesRegex(ResponseError, "timed out"):
            await read(client)
        await asyncio.wait_for(self.disconnected.wait(), 2)

    async def test_cancellation_propagates_and_closes_stream(self):
        client = await self.endpoint(stall=True)
        received = asyncio.Event()

        async def consume():
            async for _ in client.stream("", ""):
                received.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(received.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(self.disconnected.wait(), 2)

    async def test_early_close_stops_at_first_delta(self):
        client = await self.endpoint(stall=True)
        async with aclosing(client.stream("", "")) as output:
            self.assertEqual(await anext(output), "ok")
        await asyncio.wait_for(self.disconnected.wait(), 2)
