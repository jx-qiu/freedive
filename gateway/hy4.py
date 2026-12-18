"""Hy4 Flash chat template and continuation boundaries."""
from . import visual

# vLLM resolves the multimodal checkpoint to its vision-language config.
MODEL_TYPE = "hy_v4_flash_vl"
VISION_MODES = ("pixels",)
TEMPERATURE = 0.9
TEXT = "text"
IMAGE = "image"


async def render(engine, messages, keys, images, first):
    tokenizer = engine.tokenizer
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        reasoning_effort="no_think", add_vision_id=False)
    if not first:
        # Hy4 synthesizes a system message even for a standalone user turn.
        # Its closing token replaces the previous EOS discarded by vLLM.
        _, end, body = text.partition(tokenizer.eos_token)
        if not end or not body.startswith(tokenizer.bos_token + "user"):
            raise ValueError("Expected the Hy4 Flash turn template")
        text = end + body
    ids = tokenizer.encode(text, add_special_tokens=False)
    return await visual.render_pixels(engine, ids, keys, images)
