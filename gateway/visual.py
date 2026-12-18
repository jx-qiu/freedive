"""Adapt in-process RGB views, patches and projected embeddings to vLLM."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, replace
import logging
import os
from time import monotonic, time

from agent.persistent import WindowFull
from agent.visual import VisualPipeline
from .pool import Embedding


def _encode(tower, image):
    start = monotonic()
    embedding = tower.encode(image)
    return embedding, (monotonic() - start) * 1000


@asynccontextmanager
async def encoder_pool(state):
    """One persistent executor and tower per local rank, shared by all sessions."""
    if state.freedive_pool is None:
        yield
        return

    from .tower import Tower

    model = state.engine_client.model_config.model
    count = state.vllm_config.parallel_config.world_size
    hub = int(os.getenv("FREEDIVE_VISION_DEVICE", "0"))
    loop = asyncio.get_running_loop()
    idle = asyncio.Queue()

    async def encode(image):
        worker = await idle.get()
        executor, tower = worker
        job = loop.run_in_executor(executor, _encode, tower, image)
        # Cancelling a turn cannot stop a running CUDA call. Return its worker
        # to the shared queue only when that call actually finishes.
        job.add_done_callback(lambda _: idle.put_nowait(worker))
        return await asyncio.shield(job)

    with ExitStack() as stack:
        executors = [stack.enter_context(ThreadPoolExecutor(
            1, thread_name_prefix=f"freedive-vision-{device}")) for device in range(count)]
        towers = await asyncio.gather(*(
            loop.run_in_executor(executor, Tower, model, device, hub)
            for device, executor in enumerate(executors)))
        for pair in zip(executors, towers):
            idle.put_nowait(pair)
        logging.getLogger("vllm.freedive").info(
            "Ready with %d vision replicas and CUDA IPC on GPU %d", count, hub)
        state.freedive_encode = encode
        try:
            yield
        finally:
            state.freedive_encode = None


def pipeline(state, mode):
    async def prepare(image):
        if mode == "prepare":
            renderer = state.openai_serving_responses.online_renderer.renderer
            return await Patches.create(renderer, image.native, image.digest), 0
        return await state.freedive_encode(image.native)

    return VisualPipeline(mode, prepare)


@dataclass(frozen=True)
class Patches:
    """An independently prepared image with its native token span."""
    tokens: list
    features: object
    position: object
    key: str

    @classmethod
    async def create(cls, renderer, image, key):
        from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

        # This speculative render may never reach the engine. Using its normal
        # sender cache would tell vLLM to omit tensors it has never received.
        prepared = await renderer.process_for_engine_async({
            "prompt_token_ids": [IMAGE_SENTINEL_BASE_ID],
            "multi_modal_data": {"image": [image]},
            "multi_modal_uuids": {"image": ["freedive-patches-" + key]},
        }, time(), skip_mm_cache=True)
        item, = prepared["mm_kwargs"]["image"]
        position, = prepared["mm_placeholders"]["image"]
        digest, = prepared["mm_hashes"]["image"]
        tokens = prepared["prompt_token_ids"]
        if item is None or position.offset or position.length != len(tokens):
            raise ValueError("Unexpected image span")
        return cls(tokens, item, position, digest)

    @classmethod
    def from_gpu(cls, item, key, pool_id, offset):
        """Only the descriptor and grid cross the engine's CPU queues."""
        import torch
        from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID, num_image_tokens
        from vllm.multimodal.inputs import (
            MultiModalBatchedField, MultiModalFieldElem, MultiModalKwargsItem, PlaceholderRange,
        )

        count = num_image_tokens(item.rows, item.cols)
        if item.span.shape[0] != count:
            raise ValueError("Embedding length does not match its image grid")
        field = MultiModalBatchedField(keep_on_cpu=True)

        def metadata(*values):
            data = torch.tensor(values, dtype=torch.int64, device="cpu")
            return MultiModalFieldElem(data=data, field=field, skip_mm_cache=True)

        features = MultiModalKwargsItem({
            "freedive_gpu": metadata(pool_id, offset, count),
            "llm_grid": metadata(item.rows, item.cols),
        })
        return cls([IMAGE_SENTINEL_BASE_ID] * count, features,
                   PlaceholderRange(offset=0, length=count), "freedive-ipc-" + key)


def assemble(ids, images):
    """Expand only the image sentinels emitted by the DeepSeek tokenizer."""
    from vllm.inputs.engine import mm_input
    from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
    from vllm.multimodal.inputs import MultiModalKwargsItems

    tokens, positions = [], []
    offsets = [i for i, token in enumerate(ids) if token == IMAGE_SENTINEL_BASE_ID]
    start = 0
    for offset, image in zip(offsets, images, strict=True):
        tokens.extend(ids[start:offset])
        positions.append(replace(image.position, offset=len(tokens)))
        tokens.extend(image.tokens)
        start = offset + 1
    tokens.extend(ids[start:])
    result = mm_input(tokens, MultiModalKwargsItems({"image": [x.features for x in images]}),
                      {"image": [x.key for x in images]}, {"image": positions})
    result.update(skip_mm_cache=True, arrival_time=time())
    return result


async def render(engine, message, content, first):
    """Use DeepSeek's own template, image-span expansion and multimodal cache."""
    engine.transfer = {}
    keys = [key for key in message["images"] if key is not None]
    items = message["vision"]
    messages = []
    if first and message["system"]:
        messages.append({"role": "system", "content": message["system"]})
    messages.append({"role": "user", "content": content})
    order = []
    ids = engine.tokenizer.apply_chat_template(
        messages, tokenize=True, image_order=order, thinking=False, enable_thinking=False,
        reasoning_effort="none", add_generation_prompt=True)
    if len(items) != len(keys) or order != list(range(len(keys))):
        raise ValueError("DeepSeek changed image order")
    if items and isinstance(items[0], Patches):
        return assemble(ids, items)
    prompt = {"prompt_token_ids": ids}
    if items:
        if isinstance(items[0], Embedding):
            offsets = await engine.lease.publish(keys, items)
            if offsets is None:
                raise WindowFull()
            patches = [Patches.from_gpu(item, key, engine.lease.pool_id, offset)
                       for item, key, offset in zip(items, keys, offsets, strict=True)]
            engine.transfer = {"vision_devices": [item.device for item in items],
                               "gpu_embedding_bytes": sum(item.nbytes for item in items),
                               "gpu_descriptor_bytes": 40 * len(items)}
            return assemble(ids, patches)
        images = [item.native for item in items]
        prompt["multi_modal_data"] = {"image": images}
        prompt["multi_modal_uuids"] = {"image": ["freedive-pixels-" + key for key in keys]}
    renderer = engine.renderer.online_renderer.renderer
    # A cancelled or over-limit update never reaches the receiver. Don't let
    # the sender cache omit the same image on a later retry or new window.
    rendered = await renderer.process_for_engine_async(prompt, time(), skip_mm_cache=bool(items))
    if items:
        rendered["skip_mm_cache"] = True
    return rendered
