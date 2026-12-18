"""Adapt in-process RGB views, patches and projected embeddings to vLLM."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
import os
from time import monotonic, time

from agent.visual import VisualPipeline

# One worker owns the tower and CUDA context. No TP collectives or LM slots.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="freedive-vision")


@lru_cache(maxsize=1)
def _tower(model_path):
    from .tower import Tower
    return Tower(model_path, int(os.getenv("FREEDIVE_VISION_DEVICE", "0")))


def _encode(model_path, image):
    tower = _tower(model_path)
    start = monotonic()
    embedding = tower.encode(image)
    return embedding, (monotonic() - start) * 1000


def pipeline(state, mode):
    async def prepare(image):
        if mode == "prepare":
            renderer = state.openai_serving_responses.online_renderer.renderer
            return await Patches.create(renderer, image.native, image.digest), 0
        model_path = state.engine_client.model_config.model
        return await asyncio.get_running_loop().run_in_executor(_worker, _encode, model_path, image.native)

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


def batch(items):
    import torch
    return {key: torch.cat([item[key] for item in items]) for key in ("image_embeds", "llm_grid")}


async def render(engine, message, content, first):
    """Use DeepSeek's own template, image-span expansion and multimodal cache."""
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
        if isinstance(items[0], dict):
            kind = "embed"
            images = items[0] if len(items) == 1 else await asyncio.to_thread(batch, items)
        else:
            kind = "pixels"
            images = [item.native for item in items]
        prompt["multi_modal_data"] = {"image": images}
        prompt["multi_modal_uuids"] = {"image": [f"freedive-{kind}-{k}" for k in keys]}
    renderer = engine.renderer.online_renderer.renderer
    return await renderer.process_for_engine_async(prompt, time())
