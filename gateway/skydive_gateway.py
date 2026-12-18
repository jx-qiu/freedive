"""In-process vLLM 0.35.0 extension for DeepSeek action sessions.

Use --middleware gateway.skydive_gateway.Gateway to run the embedded agent.
Each context window owns a resumable engine request.
"""
import asyncio
import os
from time import monotonic
from uuid import uuid4

from agent.persistent import WindowFull, image_label
from . import visual
from .pool import Lease


class Gateway:
    """Run the WebSocket agent inside the vLLM application lifetime."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "lifespan":
            return await self.app(scope, receive, send)

        from .embedded import with_agent

        router = scope["app"].router
        lifespan = router.lifespan_context
        router.lifespan_context = with_agent(lifespan)
        try:
            await self.app(scope, receive, send)
        finally:
            router.lifespan_context = lifespan


class Engine:
    def __init__(self, state):
        from vllm.engine.protocol import StreamingInput
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        self.client = state.engine_client
        self.lease = Lease(state.freedive_pool)
        self.transfer = {}
        self.renderer = state.openai_serving_responses
        self.limit = self.client.model_config.max_model_len
        self.slots = state.vllm_config.scheduler_config.max_num_seqs
        self.tokenizer = self.client.get_tokenizer()
        self.chunk = StreamingInput
        self.params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=4096,
                                     output_kind=RequestOutputKind.DELTA)
        self.pending = asyncio.Queue(maxsize=1)

    async def render(self, message, first):
        content = []
        if message["prefix"]:
            content.append({"type": "input_text", "text": message["prefix"]})
        for slot, image in enumerate(message["images"], 1):
            content.append({"type": "input_text", "text": image_label(slot, image is None)})
            if image is not None:
                content.append({"type": "input_image"})
        content.append({"type": "input_text", "text": message["prompt"]})
        prompt = await visual.render(self, message, content, first)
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
    await send(dict(type="ready", limit=engine.limit, slots=engine.slots))
    used = 0
    output = engine.generate()
    full = dict(type="full")
    try:
        while True:
            try:
                message = await asyncio.wait_for(incoming.get(), idle_seconds)
            except TimeoutError:
                return
            start = monotonic()
            try:
                prompt = await engine.render(message, first=not used)
            except WindowFull:
                full["gpu_buffer_full"] = True
                break
            size = len(prompt["prompt_token_ids"])
            # Refuse before enqueue. Oversize streaming updates may otherwise be
            # silently discarded while the caller waits forever for an answer.
            if used + size + engine.params.max_tokens > engine.limit:
                break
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
                                    context_tokens=used, render_ms=round((ready - start) * 1000, 2),
                                    transfer=engine.transfer))
                    break
            else:
                raise RuntimeError("Engine ended before action boundary")
    finally:
        # The worker fence must follow a successful abort. On failure quarantine
        # those offsets rather than risk overwriting a still-readable span.
        async def close():
            await output.aclose()
            await engine.lease.aclose()

        closing = asyncio.create_task(close())
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            await closing
            raise
    # The consumer closes this channel immediately upon receiving 'full'.
    await send(full)
