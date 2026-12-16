import asyncio
from contextlib import aclosing
import json
import unittest
from unittest.mock import patch

import httpx

from agent.responses import ResponseError, Responses


BASE = "https://gateway.invalid/v1/"
KEY = "secret-test-key"
DONE = 'data: {"type":"response.completed","response":{"usage":{"input_tokens":8}}}\n\n'
DELTA = 'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'


def mock_client(handler, base=BASE, timeout=2.0, **kwargs):
    factory = httpx.AsyncClient

    def build(**options):
        return factory(transport=httpx.MockTransport(handler), **options)

    with patch("agent.responses.httpx.AsyncClient", side_effect=build) as create:
        client = Responses(base, "test-model", KEY, timeout=timeout, **kwargs)
        assert create.call_args.kwargs["trust_env"] is False
        assert create.call_args.kwargs["follow_redirects"] is False
        return client


async def read(client, *args, **kwargs):
    return [t async for t in client.stream("rules", "input", *args, **kwargs)]


class SuspendedStream(httpx.AsyncByteStream):
    def __init__(self):
        self.closed = False
        self.waiting = asyncio.Event()

    async def __aiter__(self):
        yield DELTA.encode()
        self.waiting.set()
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


class ResponsesTests(unittest.IsolatedAsyncioTestCase):
    async def test_system_curl_streaming_to_loopback(self):
        received = []

        async def respond(reader, writer):
            headers = (await reader.readuntil(b"\r\n\r\n")).decode().splitlines()
            size = next(int(line.split(":")[1]) for line in headers if line.lower().startswith("content-length:"))
            received.append((headers, json.loads(await reader.readexactly(size))))
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            writer.write((DELTA + DONE).encode())
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(respond, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with Responses(f"http://127.0.0.1:{port}/v1", "test", KEY, system_curl=True) as client:
                self.assertEqual(await read(client, (b"image",)), ["ok"])
                self.assertEqual(client.usage, {"input_tokens": 8})
        headers, body = received[0]
        self.assertIn(f"Authorization: Bearer {KEY}", headers)
        self.assertNotIn(KEY, json.dumps(body))
        self.assertTrue(body["stream"])
        self.assertEqual(body["reasoning"], {"effort": "none"})
        self.assertEqual(headers[0], "POST /v1/responses HTTP/1.1")

    async def test_native_adaptive_effort_for_images_and_text(self):
        def handler(request):
            body = json.loads(request.content)
            self.assertEqual(body["reasoning"], {"effort": "adaptive"})
            return httpx.Response(200, text=DELTA + DONE)

        async with mock_client(handler, reasoning="adaptive") as client:
            await read(client, (b"image",))
            await read(client)

    async def test_explicit_output_limit(self):
        data = {"type": "response.incomplete", "response": {
            "incomplete_details": {"reason": "max_output_tokens"}, "message": KEY}}
        async with mock_client(lambda _: httpx.Response(200, text="data: " + json.dumps(data) + "\n\n")) as client:
            with self.assertRaisesRegex(ResponseError, "output token limit") as caught:
                await read(client)
            self.assertNotIn(KEY, str(caught.exception))

    async def test_multimodal_request_and_stream(self):
        def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "https://gateway.invalid/v1/responses")
            self.assertEqual(request.headers["authorization"], f"Bearer {KEY}")
            self.assertEqual(request.headers["accept"], "text/event-stream")
            body = json.loads(request.content)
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
            self.assertNotIn(KEY.encode(), request.content)
            return httpx.Response(200, text=(
                ': heartbeat\r\n\r\ndata: {"type":"response.created"}\r\n\r\n'
                'event: response.output_text.delta\r\ndata: {\r\ndata: "delta":"你好"}\r\n\r\n'
                + DELTA + DONE + "data: [DONE]\n\n"
            ))

        async with mock_client(handler) as client:
            self.assertEqual(await read(client, (b"\xff\xd8\xff", b"crop"), 64), ["你好", "ok"])
            self.assertEqual(client.usage, {"input_tokens": 8})
        with self.assertRaises(ResponseError):
            await read(client)

    async def test_explicit_endpoint_and_loopback(self):
        def handler(request):
            self.assertEqual(request.url.path, "/custom/v1/responses")
            body = json.loads(request.content)
            self.assertEqual(len(body["input"][0]["content"]), 1)
            self.assertEqual(body["max_output_tokens"], 512)
            return httpx.Response(200, text=DELTA + DONE)

        for host in ("127.0.0.1", "localhost", "[::1]"):
            async with mock_client(handler, f"http://{host}:8000/custom/v1/responses/") as client:
                self.assertEqual(await read(client), ["ok"])

    def test_rejects_ambiguous_or_insecure_configuration(self):
        for url in (
            "http://gateway.invalid", "http://localhost.evil.invalid/v1",
            "http://127.0.0.1@evil.invalid/v1", "https://user:pw@host.invalid/v1",
            "https://gateway.invalid/v1?key=" + KEY, "https://gateway.invalid/#" + KEY,
            "file:///tmp/api", "http://", "v1/responses", "https://localhost:bad",
            "https://xn--/v1", "https://gateway.invalid:65536/v1",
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

    async def test_usage_only_includes_last_completed_counts(self):
        event = {"type": "response.completed", "response": {"usage": {
            "input_tokens": 20, "input_tokens_details": {"cached_tokens": 10, "extra": KEY},
            "output_tokens": KEY, "error": KEY,
        }}}
        replies = iter([DELTA + "data: " + json.dumps(event) + "\n\n", DELTA, DELTA + DONE])
        async with mock_client(lambda _: httpx.Response(200, text=next(replies))) as client:
            await read(client)
            with self.assertRaises(ResponseError):
                await read(client)
            self.assertEqual(client.usage, {
                "input_tokens": 20, "input_tokens_details": {"cached_tokens": 10},
            })
            await read(client)
            self.assertEqual(client.usage, {"input_tokens": 8})

    async def test_http_errors_and_redirects_do_not_leak_secrets(self):
        for code in (307, 401, 429, 500):
            calls = []

            def handler(request):
                calls.append(str(request.url))
                return httpx.Response(code, headers={"location": "https://other.invalid/"}, text=KEY)

            async with mock_client(handler) as client:
                with self.assertRaisesRegex(ResponseError, str(code)) as caught:
                    await read(client)
            self.assertNotIn(KEY, str(caught.exception))
            self.assertEqual(calls, ["https://gateway.invalid/v1/responses"])

    async def test_truncation_malformed_and_failure_events(self):
        for suffix in (
            "", "data: [DONE]\n\n", "data: {truncated", "data: bad json\n\n",
            "data: []\n\n", 'data: {"type":"response.output_text.delta","delta":null}\n\n',
            'data: {"type":"response.completed","response":{"status":"incomplete"}}\n\n',
            *(f'data: {json.dumps({"type": k, "message": KEY})}\n\n' for k in (
                "error", "response.failed", "response.incomplete", "response.cancelled",
                "response.refusal.delta", "response.refusal.done",
            )),
        ):
            async with mock_client(lambda _: httpx.Response(200, text=DELTA + suffix)) as client:
                with self.subTest(suffix=suffix), self.assertRaises(ResponseError) as caught:
                    await read(client)
                self.assertEqual(client.usage, {})
                self.assertNotIn(KEY, str(caught.exception))

    async def test_transport_errors_are_sanitized(self):
        for error in (httpx.ConnectError(KEY), httpx.ReadTimeout(KEY)):
            def handler(request):
                raise error

            async with mock_client(handler) as client:
                with self.assertRaises(ResponseError) as caught:
                    await read(client)
                self.assertNotIn(KEY, str(caught.exception))

    async def test_timeout_closes_stream(self):
        stream = SuspendedStream()
        async with mock_client(lambda _: httpx.Response(200, stream=stream), timeout=0.05) as client:
            with self.assertRaisesRegex(ResponseError, "timed out"):
                await read(client)
            self.assertTrue(stream.closed)

    async def test_cancellation_propagates_and_closes_stream(self):
        stream = SuspendedStream()
        async with mock_client(lambda _: httpx.Response(200, stream=stream)) as client:
            task = asyncio.create_task(read(client))
            await asyncio.wait_for(stream.waiting.wait(), timeout=1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(stream.closed)

    async def test_early_close_stops_at_first_delta(self):
        stream = SuspendedStream()
        async with mock_client(lambda _: httpx.Response(200, stream=stream)) as client:
            async with aclosing(client.stream("", "")) as output:
                self.assertEqual(await anext(output), "ok")
            self.assertTrue(stream.closed)
            self.assertFalse(stream.waiting.is_set())
