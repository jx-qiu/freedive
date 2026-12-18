"""Render Hy4 turns without loading vLLM, weights or a desktop."""
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from gateway import hy4
from gateway.skydive_gateway import Engine, adapter_for


START = "<｜hy_start:opensource｜>"
END = "<｜hy_end:opensource｜>"
MIDDLE = "<｜hy_middle:opensource｜>"
HEADER = START + "system" + MIDDLE + "<｜reasoning_mode:opensource｜>reasoning_effort:no_think" + END
TURN = (START + "user" + MIDDLE + "now" + END
        + START + "assistant" + MIDDLE + "<think:opensource></think:opensource>")


class Hy4Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = Engine.__new__(Engine)
        self.engine.adapter = adapter_for("hy_v4_flash_vl")
        self.template = Mock(return_value=HEADER + TURN)
        self.encode = Mock(return_value=[120000, 11, 12])
        self.engine.tokenizer = SimpleNamespace(
            apply_chat_template=self.template, encode=self.encode, bos_token=START, eos_token=END)
        self.process = AsyncMock(side_effect=lambda prompt, *args, **kwargs: prompt)
        renderer = SimpleNamespace(process_for_engine_async=self.process)
        self.engine.renderer = SimpleNamespace(online_renderer=SimpleNamespace(renderer=renderer))

    def test_model_selection_is_explicit(self):
        self.assertIs(self.engine.adapter, hy4)
        with self.assertRaisesRegex(ValueError, "Unsupported Freedive model"):
            adapter_for("unknown")

    def test_text_only_hy4_cannot_serve_desktop_images(self):
        with self.assertRaisesRegex(ValueError, "Unsupported Freedive model"):
            adapter_for("hy_v4_flash")

    async def test_first_turn_uses_native_template_and_preserves_image_order(self):
        a, b = SimpleNamespace(native=object()), SimpleNamespace(native=object())
        message = dict(system="rules", prefix="goal", prompt="now",
                       images=["b", None, "a"], vision=[b, a])
        prompt = await self.engine.render(message, first=True)
        self.template.assert_called_once_with([
            {"role": "system", "content": "rules"},
            {"role": "user", "content": [
                {"type": "text", "text": "goal"},
                {"type": "text", "text": "\nImage 1:\n"},
                {"type": "image"},
                {"type": "text", "text": "\nImage 2 unchanged since last turn.\n"},
                {"type": "text", "text": "\nImage 3:\n"},
                {"type": "image"},
                {"type": "text", "text": "now"},
            ]},
        ], tokenize=False, add_generation_prompt=True, reasoning_effort="no_think", add_vision_id=False)
        self.encode.assert_called_once_with(HEADER + TURN, add_special_tokens=False)
        self.assertEqual(prompt["multi_modal_data"]["image"], [b.native, a.native])
        self.assertEqual(prompt["multi_modal_uuids"]["image"], ["freedive-pixels-b", "freedive-pixels-a"])
        self.assertTrue(prompt["skip_mm_cache"])

    async def test_continuation_keeps_one_eos_and_drops_the_synthetic_system(self):
        message = dict(system=None, prefix="", prompt="now", images=[], vision=[])
        prompt = await self.engine.render(message, first=False)
        self.encode.assert_called_once_with(END + TURN, add_special_tokens=False)
        self.assertEqual(prompt, {"prompt_token_ids": self.encode.return_value})
        self.assertEqual(self.template.call_args.args[0], [
            {"role": "user", "content": [{"type": "text", "text": "now"}]}])

    async def test_invalid_boundary_never_reaches_vllm(self):
        for text in (START + "system", HEADER + START + "assistant"):
            self.template.return_value = text
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "turn template"):
                await self.engine.render(dict(prefix="", prompt="now", images=[], vision=[]), first=False)
        self.process.assert_not_awaited()
