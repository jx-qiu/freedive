"""Session-scoped native images for the loopback vLLM API process."""
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
import logging
import os
import secrets
import struct
from time import monotonic, time

from PIL import Image

# One worker owns the tower and CUDA context. No TP collectives or LM slots.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="freedive-vision")
_tower = None
_sessions = {}
CAPACITY = 16


def unpack(packet):
    if len(packet) < 8:
        raise ValueError("Missing RGB header")
    width, height = struct.unpack_from("!II", packet)
    if not (0 < width <= 2560 and 0 < height <= 2560 and width * height <= 2048 * 1024
            and len(packet) == 8 + 3 * width * height):
        raise ValueError("Invalid RGB frame")
    return sha256(packet).hexdigest(), Image.frombytes("RGB", (width, height), memoryview(packet)[8:])


def prepare(packet, model_path, encode):
    global _tower
    digest, image = unpack(packet)
    if not encode:
        return digest, image, 0
    if _tower is None:
        from .tower import Tower
        _tower = Tower(model_path, int(os.getenv("FREEDIVE_VISION_DEVICE", "0")))
    start = monotonic()
    embedding = _tower.encode(image)
    return digest, embedding, round((monotonic() - start) * 1000, 2)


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


async def endpoint(socket):
    """Binary RGB in, opaque references out. No caller-supplied filesystem paths or tensors."""
    from starlette.websockets import WebSocketDisconnect

    mode = socket.query_params.get("mode")
    if "origin" in socket.headers or mode not in {"pixels", "embed", "patch"}:
        await socket.close(code=1008)
        return
    await socket.accept()
    owner = secrets.token_hex(16)
    frames = _sessions[owner] = OrderedDict()
    try:
        model_path = socket.app.state.engine_client.model_config.model
        await socket.send_json(dict(owner=owner, capacity=CAPACITY))
        while True:
            packet = await socket.receive_bytes()
            start = monotonic()
            key, value, encode_ms = await asyncio.get_running_loop().run_in_executor(
                _worker if mode == "embed" else None, prepare, packet, model_path, mode == "embed")
            del packet
            if mode == "patch":
                renderer = socket.app.state.openai_serving_responses.online_renderer.renderer
                value = await Patches.create(renderer, value, key)
            frames[key] = value
            frames.move_to_end(key)
            if len(frames) > CAPACITY:
                frames.popitem(last=False)
            await socket.send_json(dict(key=key, encode_ms=encode_ms,
                                        prepare_ms=round((monotonic() - start) * 1000, 2)))
    except (WebSocketDisconnect, OSError):
        pass
    except Exception:
        logging.getLogger(__name__).exception("Vision preparation failed")
        await socket.close(code=1011)
    finally:
        del _sessions[owner]


def batch(items):
    if len(items) == 1:
        return items[0]
    import torch
    return {key: torch.cat([item[key] for item in items]) for key in ("image_embeds", "llm_grid")}


async def render(engine, message, content, first):
    """Use DeepSeek's own template, image-span expansion and multimodal cache."""
    keys = [key for key in message["images"] if key is not None]
    frames = _sessions[message["vision"]]
    items = [frames[key] for key in keys]
    messages = []
    if first and message["system"]:
        messages.append({"role": "system", "content": message["system"]})
    messages.append({"role": "user", "content": content})
    order = []
    ids = engine.tokenizer.apply_chat_template(
        messages, tokenize=True, image_order=order, thinking=False, enable_thinking=False,
        reasoning_effort="none", add_generation_prompt=True)
    if order != list(range(len(keys))):
        raise ValueError("DeepSeek changed image order")
    if items and isinstance(items[0], Patches):
        return assemble(ids, items)
    prompt = {"prompt_token_ids": ids}
    if items:
        encoded = isinstance(items[0], dict)
        images = await asyncio.to_thread(batch, items) if encoded else items
        kind = "embed" if encoded else "pixels"
        prompt["multi_modal_data"] = {"image": images}
        prompt["multi_modal_uuids"] = {"image": [f"freedive-{kind}-{k}" for k in keys]}
    renderer = engine.renderer.online_renderer.renderer
    return await renderer.process_for_engine_async(prompt, time())
