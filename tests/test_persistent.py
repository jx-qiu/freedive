"""Validate the DeepSeek streaming input template without loading a model."""
from types import SimpleNamespace
import unittest

from gateway.skydive_gateway import Engine


class BoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_replace_bos_without_moving_visual_placeholders(self):
        original = {"prompt_token_ids": [0, 8, 5, 7], "mm_placeholders": {"image": [2]}}
        engine = Engine.__new__(Engine)
        engine.models = SimpleNamespace(is_base_model=lambda name: name == "test")
        engine.tokenizer = SimpleNamespace(bos_token_id=0, eos_token_id=1, convert_tokens_to_ids=lambda s: 8)
        engine.request = dict

        async def render(request, previous):
            parts = request["input"][0]["content"]
            self.assertIn("Image 1 unchanged", parts[0]["text"])
            self.assertEqual(parts[2]["type"], "input_image")
            return SimpleNamespace(engine_input=original)

        engine.renderer = SimpleNamespace(_render_resolved_response_inputs=render)
        prompt = await engine.render(dict(model="test", prefix="", prompt="now", images=[None, "JPEG"]), False)
        self.assertEqual(prompt["prompt_token_ids"], [1, 8, 5, 7])
        self.assertEqual(prompt["mm_placeholders"], original["mm_placeholders"])
        self.assertEqual(original["prompt_token_ids"][0], 0)
