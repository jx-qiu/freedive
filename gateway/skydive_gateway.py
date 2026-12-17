"""In-process vLLM 0.35.0 extension for DeepSeek action sessions.

Serve on the existing loopback vLLM port with --middleware skydive_gateway.Gateway.
One WebSocket owns one resumable engine request, through one context window.
"""
import asyncio
from contextlib import aclosing
import logging
import os
import traceback
from time import monotonic
from uuid import uuid4


class Gateway:
    """Register a route inside vLLM's existing authentication middleware."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            from starlette.routing import WebSocketRoute

            scope["app"].router.routes.append(WebSocketRoute("/v1/skydive", endpoint))
        await self.app(scope, receive, send)


class Engine:
    def __init__(self, state):
        from vllm.engine.protocol import StreamingInput
        from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        self.client = state.engine_client
        self.models = state.openai_serving_models
        self.renderer = state.openai_serving_responses
        self.limit = self.client.model_config.max_model_len
        self.slots = state.vllm_config.scheduler_config.max_num_seqs
        self.tokenizer = self.client.get_tokenizer()
        self.request = ResponsesRequest
        self.chunk = StreamingInput
        self.params = SamplingParams(temperature=0, max_tokens=4096, output_kind=RequestOutputKind.DELTA)
        self.pending = asyncio.Queue(maxsize=1)

    async def render(self, message, first):
        model = message["model"]
        if not self.models.is_base_model(model):
            raise ValueError("Wrong model")
        content = []
        if message["prefix"]:
            content.append({"type": "input_text", "text": message["prefix"]})
        # Permit only inline images. Never ask the renderer to fetch a client URL.
        for slot, image in enumerate(message["images"], 1):
            if slot > 3:
                raise ValueError("Too many images")
            if image is None:
                content.append({"type": "input_text", "text": f"\nImage {slot} unchanged since last turn.\n"})
            else:
                content.append({"type": "input_text", "text": f"\nImage {slot}:\n"})
                content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + image})
        content.append({"type": "input_text", "text": message["prompt"]})
        request = self.request(model=model, instructions=message["system"] if first else None,
                               input=[{"role": "user", "content": content}],
                               reasoning={"effort": "none"}, store=False, stream=True,
                               chat_template_kwargs={"thinking": False, "enable_thinking": False})
        result = await self.renderer._render_resolved_response_inputs(request, None)
        if not hasattr(result, "engine_input"):
            raise ValueError("Cannot render multimodal input")
        prompt = result.engine_input
        if not first:
            # vLLM discards the previous chunk's sampled EOS. Each fresh DeepSeek
            # user message renders as BOS, User, ..., Assistant, /think. Replace
            # just BOS, keeping all multimodal placeholder offsets unchanged.
            ids = prompt["prompt_token_ids"]
            tokenizer = self.tokenizer
            if (ids[:2] != [tokenizer.bos_token_id, tokenizer.convert_tokens_to_ids("<｜User｜>")]
                    or tokenizer.eos_token_id is None):
                raise ValueError("Expected the DeepSeek turn template")
            prompt = dict(prompt, prompt_token_ids=[tokenizer.eos_token_id, *ids[1:]])
        return prompt

    async def inputs(self):
        while True:
            yield self.chunk(prompt=await self.pending.get())

    def generate(self):
        return self.client.generate(self.inputs(), self.params, "skydive-" + uuid4().hex)


async def serve_session(engine, incoming, send):
    """Serialize updates. Only a successful boundary allows another append."""
    idle_seconds = int(os.environ.get("SKYDIVE_GATEWAY_IDLE_SECONDS", 86400))
    if idle_seconds <= 0:
        raise ValueError("SKYDIVE_GATEWAY_IDLE_SECONDS must be positive")
    await send(dict(type="ready", version=1, limit=engine.limit, slots=engine.slots))
    used = 0
    async with aclosing(engine.generate()) as output:
        while True:
            try:
                message = await asyncio.wait_for(incoming.get(), idle_seconds)
            except TimeoutError:
                return
            start = monotonic()
            prompt = await engine.render(message, first=not used)
            size = len(prompt["prompt_token_ids"])
            # Refuse before enqueue. Oversize streaming updates may otherwise be
            # silently discarded while the caller waits forever for an answer.
            if used + size + engine.params.max_tokens > engine.limit:
                await send(dict(type="full"))
                return
            ready = monotonic()
            await engine.pending.put(prompt)
            count = 0
            async for result in output:
                chunk, = result.outputs
                count += len(chunk.token_ids)
                if chunk.finish_reason is not None and chunk.finish_reason != "stop":
                    raise RuntimeError("Incomplete action batch")
                if chunk.text:
                    await send(dict(type="delta", text=chunk.text))
                if chunk.finish_reason is not None:
                    if result.finished or not count:
                        raise RuntimeError("Unresumable action batch")
                    # The next chunk supplies the EOS again.
                    used += size + count - 1
                    await send(dict(type="end", input_tokens=size, output_tokens=count,
                                    context_tokens=used, render_ms=round((ready - start) * 1000, 2)))
                    break
            else:
                raise RuntimeError("Engine ended before action boundary")


async def endpoint(socket):
    from starlette.websockets import WebSocketDisconnect

    if "origin" in socket.headers:
        await socket.close(code=1008)
        return
    await socket.accept()
    incoming = asyncio.Queue(maxsize=1)

    async def receive():
        while True:
            incoming.put_nowait(await socket.receive_json())

    # A user interrupt must abort even whilst generate() awaits the first token.
    tasks = []
    try:
        engine = Engine(socket.app.state)
        tasks = [asyncio.create_task(receive()),
                 asyncio.create_task(serve_session(engine, incoming, socket.send_json))]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        await socket.close()
    except (WebSocketDisconnect, OSError):
        pass
    except Exception as error:
        where = traceback.extract_tb(error.__traceback__)[-1]
        logging.getLogger(__name__).warning("Skydive session ended (%s in %s:%s)",
                                           type(error).__name__, where.name, where.lineno)
        await socket.close(code=1011)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
