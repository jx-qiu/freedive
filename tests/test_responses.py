"""Exercise the pooled HTTP transport with a local streaming endpoint."""
import asyncio
from contextlib import aclosing
import json
import re
import unittest
from unittest.mock import patch

import httpx

from agent.actions import BATCH_PATTERN, TURN_PATTERN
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
    def test_optional_observation_precedes_a_valid_action_batch(self):
        grammar = re.compile(TURN_PATTERN)
        for command in ('scroll 1 down', 'type "22"\npress enter', 'done "confirmed"', 'recall 2'):
            self.assertIsNotNone(grammar.fullmatch(command))
            self.assertIsNotNone(grammar.fullmatch('seen "22 shown"\n' + command))
        for response in ('seen "ok"', 'seen "ok"\nscroll 2 near', 'seen "a"\nseen "b"\npress tab',
                         'recall 0', 'recall 1\npress tab'):
            self.assertIsNone(grammar.fullmatch(response))

    async def endpoint(self, *, stall=False, keep_alive=False, key=KEY, timing=None, **options):
        self.connections = 0
        self.requests = []
        self.payload = DELTA + DONE
        self.status = 200
        self.disconnected = asyncio.Event()

        async def respond(reader, writer):
            self.connections += 1
            try:
                while True:
                    try:
                        headers = (await reader.readuntil(b"\r\n\r\n")).decode().splitlines()
                    except asyncio.IncompleteReadError:
                        return
                    size = next(int(h.split(":")[1]) for h in headers if h.lower().startswith("content-length:"))
                    self.requests.append((headers, json.loads(await reader.readexactly(size))))
                    writer.write(f"HTTP/1.1 {self.status} Test\r\nContent-Type: text/event-stream\r\n".encode())
                    if timing:
                        writer.write(f"Server-Timing: {timing}\r\n".encode())
                    if self.status == 307:
                        writer.write(b"Location: /unexpected\r\n")
                    if keep_alive:
                        writer.write(b"Transfer-Encoding: chunked\r\nSet-Cookie: id=abc; Path=/\r\n\r\n")
                        for chunk in (self.payload.encode(), b"data: [DONE]\n\n"):
                            writer.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                            await writer.drain()
                            await asyncio.sleep(0)
                        writer.write(b"0\r\n\r\n")
                        await writer.drain()
                    else:
                        writer.write(b"\r\n" + (DELTA if stall else self.payload).encode())
                        await writer.drain()
                        if stall:
                            await reader.read()
                        return
            finally:
                writer.close()
                await writer.wait_closed()
                self.disconnected.set()

        server = await self.enterAsyncContext(await asyncio.start_server(respond, "127.0.0.1", 0))
        port = server.sockets[0].getsockname()[1]
        client = Responses(f"http://127.0.0.1:{port}/v1", "test-model", key, **options)
        self.addAsyncCleanup(client.aclose)
        return client

    async def test_keyless_local_vllm_constrains_visual_batches_only(self):
        client = await self.endpoint(key=None)
        models = httpx.Response(200, json={"data": [{"id": "test-model", "owned_by": "vllm"}]})
        with patch.object(client._http, "get", return_value=models) as get:
            await client.detect_vllm()
            self.assertTrue(get.await_args.args[0].endswith("/v1/models"))
        await read(client, (b"screen", b"window"), pattern=BATCH_PATTERN)
        await read(client, (b"screen",))
        await read(client)
        (headers, action), (_, review), (_, summary) = self.requests
        self.assertFalse(any(h.lower().startswith("authorization:") for h in headers))
        self.assertEqual(action["tool_choice"], "none")
        grammar = re.compile(action["structured_outputs"]["regex"])
        for batch in ('open "Calendar"', 'press cmd+n', 'press cmd+a\ntype "Maya"\npress enter',
                      'type "A"\nclick 1 10 25', 'move 2 3 4\n' * 5 + 'scroll 2 down 3 4 20',
                      'press cmd+shift+z', 'press 9', 'press f12', 'press option+left',
                      'hold shift+a+space 5000', 'hold ctrl 1', 'hold 1 15', 'right 1 4 5', 'drag 2 1 2 to 2 3 4',
                      'delta 2 1 2 -4096 4096', 'hold 1 3 4 right 5000',
                      'click 2 4 5', 'click 2 "Settings"', 'double 2 4 5', 'inspect 2 3 4 5 6',
                      r'type "A \"quote\""', 'done "verified"', 'stop "need input"'):
            self.assertIsNotNone(grammar.fullmatch(batch), batch)
        for batch in ('open "Calendar"\npress cmd+n', 'click 1 4 5\ntype "x"', 'press enter\npress cmd+a',
                      'scroll 1 down 4 5 20\nclick 1 4 5', 'read "x"\npress enter', 'type "x"\ndone "ok"',
                      'note "x"\nstop "blocked"', 'move 1 3 4\n' * 6 + 'press enter',
                      'wait 20\ntype "x"', 'done "ok"\npress escape', "press cmd+q",
                      'press a\npress b', 'hold left 5\npress left', 'hold a 5001', 'press a+b', 'press cmd+l 3000',
                      'press f13', 'hold 2 1 2 left 0', 'hold 1 3 4 right 5001', 'delta 1 2 3 -4097 4',
                      'drag 2 1 2 to 2 3', 'drag 2 1 2 to 1 3 4', 'drag 2 1 2 3 4',
                      'right 2 1 2\npress tab', 'drag 2 1 2 to 2 3 4\npress tab',
                      'wait 3000', 'click 4 5', 'move 0 2 3', 'inspect 3 1 2 3 4', 'double 2 4 5\npress tab',
                      "Here's my plan", 'type "x" press enter', 'search "Maya"', 'follow 1'):
            self.assertIsNone(grammar.fullmatch(batch), batch)
        self.assertNotIn("structured_outputs", summary)
        self.assertNotIn("structured_outputs", review)

    async def test_no_vendor_extensions_without_matching_vllm_model(self):
        client = await self.endpoint()
        for result in (httpx.Response(404), httpx.Response(200, json={"data": [
                {"id": "other", "owned_by": "vllm"}, {"id": "test-model", "owned_by": "gateway"}]})):
            with patch.object(client._http, "get", return_value=result):
                await client.detect_vllm()
            await read(client, (b"image",), pattern=BATCH_PATTERN)
            self.assertNotIn("structured_outputs", self.requests[-1][1])
        async with aclosing(Responses(BASE, "model", KEY)) as remote:
            with patch.object(remote._http, "get") as get:
                await remote.detect_vllm()
                get.assert_not_awaited()

    async def test_reuses_connection_across_turns_and_releases_it(self):
        client = await self.endpoint(keep_alive=True)
        for images in ((b"screen",), (), (b"next screen",)):
            self.assertEqual(await read(client, images), ["ok"])
        self.assertEqual(self.connections, 1)
        self.assertEqual(len(self.requests), 3)
        self.assertFalse(any(h.lower().startswith("cookie:") for headers, _ in self.requests for h in headers))
        await client.aclose()
        await asyncio.wait_for(self.disconnected.wait(), 2)

    async def test_multimodal_request_and_stream(self):
        client = await self.endpoint()
        self.payload = (
            ': heartbeat\r\n\r\ndata: {"type":"response.created"}\r\n\r\n'
            'event: response.output_text.delta\r\ndata: {\r\ndata: "delta":"你好"}\r\n\r\n'
            + DELTA + DONE + "data: [DONE]\n\n"
        )
        self.assertEqual(await read(client, (b"\xff\xd8\xff", b"crop"), 64, prefix="history"), ["你好", "ok"])
        self.assertGreaterEqual(client.diagnostics["ttft_ms"], client.diagnostics["first_event_ms"])
        self.assertGreaterEqual(client.diagnostics["stream_span_ms"], 0)
        self.assertNotIn("server_prefill_ms", client.diagnostics)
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
            {"type": "input_text", "text": "history"},
            {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/"},
            {"type": "input_image", "image_url": "data:image/jpeg;base64,Y3JvcA=="},
            {"type": "input_text", "text": "input"},
        ]}])

    async def test_shared_prefix_and_numeric_provider_timing_only(self):
        client = await self.endpoint(timing="prefill;dur=13.5, decode;dur=8, private;desc=secret")
        for data in (b"one", b"two"):
            await read(client, (data,), prefix="goal\nhistory\n")
        previous, current = [body["input"][0]["content"] for _, body in self.requests]
        self.assertEqual(previous[0], current[0])
        self.assertNotEqual(previous[1], current[1])
        self.assertEqual(client.diagnostics["server_prefill_ms"], 13.5)
        self.assertEqual(client.diagnostics["server_decode_ms"], 8)
        self.assertNotIn("secret", json.dumps(client.diagnostics))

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
        for key in (" ", KEY + "\r\nHeader: bad"):
            with self.assertRaises(ResponseError):
                Responses(BASE, "model", key)
        for timeout in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ResponseError):
                Responses(BASE, "model", KEY, timeout)

    async def test_fallback_uses_one_final_source_after_success(self):
        client = await self.endpoint()
        text = 'click 1 12 20'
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
        refusal = message("click 1 1 2")
        refusal["content"].append({"type": "refusal", "refusal": KEY})
        for suffix in ("", "data: [DONE]\n\n", sse("response.failed"),
                       sse("response.incomplete"), sse("response.cancelled"),
                       sse("response.completed", response={"output": [message("click 1 1 2") | {"status": "incomplete"}]}),
                       sse("response.completed", response={"output": [refusal]})):
            self.payload = sse("response.output_text.done", text="click 1 1 2") + suffix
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
        async with aclosing(Responses(BASE, "model", KEY)) as client:
            self.assertFalse(client._http.trust_env)
            with patch("httpx.AsyncClient.send", side_effect=httpx.ConnectError(KEY)):
                with self.assertRaisesRegex(ResponseError, "transport failed") as caught:
                    await read(client)
        self.assertNotIn(KEY, str(caught.exception))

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
        async with aclosing(client.stream("", "", pattern=TURN_PATTERN)) as output:
            self.assertEqual(await anext(output), "ok")
        await asyncio.wait_for(self.disconnected.wait(), 2)

    async def test_action_stream_continues_while_waiting_for_ack(self):
        client = await self.endpoint()
        received = asyncio.Event()

        async def events(*args):
            yield {"type": "response.output_text.delta", "delta": "press left\n"}
            yield {"type": "response.output_text.delta", "delta": "press right"}
            received.set()
            yield {"type": "response.incomplete"}

        with patch("agent.responses._events", events):
            async with aclosing(client.stream("", "", pattern=TURN_PATTERN)) as output:
                self.assertEqual(await anext(output), "press left\n")
                await asyncio.wait_for(received.wait(), 1)
                self.assertEqual(client.diagnostics["event_types"]["response.output_text.delta"], 2)
                self.assertEqual(await anext(output), "press right")
                with self.assertRaises(ResponseError):
                    await anext(output)
