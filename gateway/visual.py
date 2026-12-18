"""Adapt GPU embeddings and Hy4 RGB views to the in-process vLLM engine."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
import logging
import os
from time import monotonic, time

from agent.persistent import WindowFull
from agent.visual import VisualPipeline
from .pool import Embedding
from .sequence import Encoder


@asynccontextmanager
async def encoder_pool(state):
    """Dispatch one FIFO wave per set of ready images, shared across sessions."""
    if state.freedive_pool is None:
        yield
        return

    model = state.engine_client.model_config.model
    count = state.vllm_config.parallel_config.world_size
    hub = int(os.getenv("FREEDIVE_VISION_DEVICE", "0"))
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    async def encode(image):
        if state.freedive_encode is not encode:
            raise RuntimeError("Vision encoder is closed")
        result = loop.create_future()
        queue.put_nowait((image, result))
        return await result

    async def dispatch_wave():
        request = await queue.get()
        wave = []
        while request is not None:
            if not request[1].cancelled():
                wave.append(request)
            if len(wave) == count or queue.empty():
                break
            request = queue.get_nowait()
        if wave:
            # Caller cancellation only cancels its own future. The entire
            # collective finishes before any rank or slot is reassigned.
            images, futures = zip(*wave)
            try:
                values = await loop.run_in_executor(executor, encoder.encode, images)
            except Exception as error:
                for future in futures:
                    if not future.done():
                        future.set_exception(error)
            else:
                for future, value in zip(futures, values, strict=True):
                    if not future.done():
                        future.set_result(value)
        return request is None

    async def dispatch():
        # Drop all references to the wave before blocking on the next image.
        while True:
            if await dispatch_wave():
                return

    with ThreadPoolExecutor(1, thread_name_prefix="freedive-vision") as executor:
        startup = loop.run_in_executor(executor, Encoder, model, count, hub, state.freedive_pool.width)
        try:
            encoder = await asyncio.shield(startup)
        except asyncio.CancelledError:
            # Construction spawns processes and keeps their GPU allocation alive.
            encoder = await startup
            await loop.run_in_executor(executor, encoder.close)
            raise
        logging.getLogger("vllm.freedive").info(
            "Sequence-parallel vision ready on %d GPUs with CUDA IPC on GPU %d", count, hub)
        task = asyncio.create_task(dispatch())
        state.freedive_encode = encode
        try:
            yield
        finally:
            state.freedive_encode = None
            queue.put_nowait(None)
            try:
                await asyncio.shield(task)
            finally:
                await loop.run_in_executor(executor, encoder.close)


def pipeline(state, mode):
    async def prepare(image):
        return await state.freedive_encode(image.native)

    return VisualPipeline(mode, prepare)


@dataclass(frozen=True)
class Patches:
    """The GPU descriptor and token span of a projected image."""
    tokens: list
    features: object
    position: object
    key: str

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


async def render(engine, ids, keys, items: list[Embedding]):
    """Publish the DeepSeek embeddings in prompt order."""
    if items:
        start = monotonic()
        offsets = await engine.lease.publish(keys, items)
        publish_ms = (monotonic() - start) * 1000
        if offsets is None:
            raise WindowFull()
        patches = [Patches.from_gpu(item, key, engine.lease.pool_id, offset)
                   for item, key, offset in zip(items, keys, offsets, strict=True)]
        engine.transfer = {"vision_devices": [item.devices for item in items],
                           "vision_tokens": sum(len(patch.tokens) for patch in patches),
                           "vision_publish_ms": round(publish_ms, 2),
                           "gpu_embedding_bytes": sum(item.nbytes for item in items),
                           "gpu_descriptor_bytes": 40 * len(items)}
        return assemble(ids, patches)
    return await render_pixels(engine, ids, keys, items)


async def render_pixels(engine, ids, keys, items):
    """Let vLLM process raw RGB inputs with the checkpoint's own image processor."""
    prompt = {"prompt_token_ids": ids}
    if items:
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
