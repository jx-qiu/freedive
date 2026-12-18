"""DeepSeek V4.1 chat template and continuation boundaries."""
from agent.visual import GPU_VISION_MODES
from . import visual

MODEL_TYPE = "deepseek_v41"
VISION_MODES = GPU_VISION_MODES
TEMPERATURE = 1.0
TEXT = "input_text"
IMAGE = "input_image"


async def render(engine, messages, keys, images, first):
    tokenizer = engine.tokenizer
    order = []
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, image_order=order, thinking=False, enable_thinking=False,
        reasoning_effort="none", add_generation_prompt=True)
    if order != list(range(len(keys))):
        raise ValueError("DeepSeek changed image order")
    prompt = await visual.render(engine, ids, keys, images)
    if first:
        return prompt

    # vLLM discards the previous chunk's sampled EOS. Replacing BOS with
    # that EOS preserves every expanded image's placeholder offset.
    ids = prompt["prompt_token_ids"]
    if (ids[:2] != [tokenizer.bos_token_id, tokenizer.convert_tokens_to_ids("<｜User｜>")]
            or tokenizer.eos_token_id is None):
        raise ValueError("Expected the DeepSeek turn template")
    return dict(prompt, prompt_token_ids=[tokenizer.eos_token_id, *ids[1:]])
