"""Exercise the direct vision protocol without a GPU, vLLM or a desktop."""

import asyncio
from contextlib import aclosing
from dataclasses import dataclass
import json
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from agent.persistent import SessionModel
from agent.vision import RGB
from gateway import visual
from gateway.skydive_gateway import Engine


class PacketTests(unittest.TestCase):
    def test_preserves_exact_pixels_and_uses_the_clients_digest(self):
        rgb = RGB(Image.frombytes("RGB", (2, 1), b"\x00\x11\x22\x33\x44\xff"))
        key, image = visual.unpack(struct.pack("!II", *rgb.size) + rgb.data)
        self.assertEqual(key, rgb.digest)
        self.assertEqual((image.mode, image.size, image.tobytes()), ("RGB", rgb.size, rgb.data))
        other, _ = visual.unpack(struct.pack("!II", 1, 2) + rgb.data)
        self.assertNotEqual(other, key)

    def test_invalid_size_and_length_rejected_before_pixel_allocation(self):
        with patch.object(Image, "frombytes", side_effect=AssertionError("invalid frame decoded")):
            with self.assertRaises((ValueError, struct.error)):
                visual.unpack(b"short")
            for width, height, delta in [(0, 1, 0), (1, 0, 0), (2561, 1, 0), (1, 2561, 0),
                                         (2048, 1025, 0), (1, 1, -1), (1, 1, 1)]:
                packet = struct.pack("!II", width, height) + bytes(width * height * 3 + delta)
                with self.subTest(size=(width, height), delta=delta), self.assertRaises(ValueError):
                    visual.unpack(packet)


class DirectRendererTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(Image.Image, "save", side_effect=AssertionError("image encoded")))
        self.enterContext(patch("base64.b64encode", side_effect=AssertionError("base64 encoded")))
        self.frames = {}
        self.enterContext(patch.object(visual, "_sessions", {"channel": self.frames, "other": {}}))
        self.engine = Engine.__new__(Engine)
        self.engine.models = SimpleNamespace(is_base_model=lambda name: name == "test")
        self.template = Mock(side_effect=self.tokenize)
        self.engine.tokenizer = SimpleNamespace(
            apply_chat_template=self.template, bos_token_id=0, eos_token_id=1,
            convert_tokens_to_ids=lambda token: 8)
        self.process = AsyncMock(side_effect=lambda prompt, arrival: prompt)
        renderer = SimpleNamespace(process_for_engine_async=self.process)
        self.engine.renderer = SimpleNamespace(online_renderer=SimpleNamespace(renderer=renderer))

    @staticmethod
    def tokenize(messages, *, image_order, **kwargs):
        parts = messages[-1]["content"]
        image_order.extend(range(sum(part["type"] == "input_image" for part in parts)))
        return [0, 8, 5, 7]

    async def render(self, images, *, first=True, owner="channel"):
        message = dict(model="test", system="rules", prefix="goal", prompt="now", images=images, vision=owner)
        return await self.engine.render(message, first)

    async def test_template_gets_only_placeholders_but_renderer_gets_original_images(self):
        a, b = Image.new("RGB", (2, 1), "red"), Image.new("RGB", (2, 1), "blue")
        self.frames.update(a=a, b=b)
        prompt = await self.render(["b", None, "a"])
        self.template.assert_called_once_with([
            {"role": "system", "content": "rules"},
            {"role": "user", "content": [
                {"type": "input_text", "text": "goal"},
                {"type": "input_text", "text": "\nImage 1:\n"},
                {"type": "input_image"},
                {"type": "input_text", "text": "\nImage 2 unchanged since last turn.\n"},
                {"type": "input_text", "text": "\nImage 3:\n"},
                {"type": "input_image"},
                {"type": "input_text", "text": "now"},
            ]},
        ], tokenize=True, image_order=[0, 1], thinking=False, enable_thinking=False,
           reasoning_effort="none", add_generation_prompt=True)
        self.assertEqual(prompt["prompt_token_ids"], [0, 8, 5, 7])
        first, second = prompt["multi_modal_data"]["image"]
        self.assertIs(first, b)
        self.assertIs(second, a)
        self.assertEqual(prompt["multi_modal_uuids"]["image"], ["freedive-pixels-b", "freedive-pixels-a"])

    async def test_embedding_batch_matches_slot_order_and_uses_separate_cache_keys(self):
        self.frames.update(a=dict(image_embeds="A", llm_grid=(1, 3)), b=dict(image_embeds="B", llm_grid=(3, 4)))
        with patch.dict(sys.modules, torch=SimpleNamespace(cat=tuple)):
            prompt = await self.render([None, "b", "a", "b"], first=False)
        self.assertEqual([m["role"] for m in self.template.call_args.args[0]], ["user"])
        self.assertEqual(prompt["prompt_token_ids"], [1, 8, 5, 7])
        self.assertEqual(prompt["multi_modal_data"]["image"],
                         dict(image_embeds=("B", "A", "B"), llm_grid=((3, 4), (1, 3), (3, 4))))
        self.assertEqual(prompt["multi_modal_uuids"]["image"],
                         ["freedive-embed-b", "freedive-embed-a", "freedive-embed-b"])
        single = await self.render(["a"])
        self.assertIs(single["multi_modal_data"]["image"], self.frames["a"])

    async def test_reordered_or_dropped_image_markers_never_reach_engine(self):
        self.frames.update(a={}, b={})
        for order in ([1, 0], [0], [0, 0]):
            self.template.side_effect = lambda messages, **kw: kw["image_order"].extend(order)
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "image order"):
                await self.render(["a", "b"])
        self.process.assert_not_awaited()

    async def test_references_must_belong_to_the_selected_channel(self):
        self.frames["present"] = Image.new("RGB", (1, 1))
        for owner, key in (("unknown", "present"), ("other", "present"), ("channel", "evicted")):
            with self.subTest(owner=owner, key=key), self.assertRaises(KeyError):
                await self.render([key], owner=owner)
        self.process.assert_not_awaited()

    async def test_window_transports_raw_rgb_once_and_references_it_after_an_identity_change(self):
        model = SessionModel("http://localhost:8000/v1", "test", vision="pixels")
        image = RGB(Image.new("RGB", (2, 2), "blue"))
        pixels = AsyncMock(close_code=None)
        pixels.recv.side_effect = [json.dumps(dict(owner="channel", capacity=16)),
                                   json.dumps(dict(key=image.digest, encode_ms=0))]
        actions = AsyncMock()
        actions.recv.side_effect = [
            json.dumps(dict(type="ready", version=1, limit=1024, slots=2)),
            *(json.dumps(dict(type="end", input_tokens=8, output_tokens=1, context_tokens=n,
                              render_ms=0)) for n in (8, 16, 24)),
        ]
        self.addAsyncCleanup(model.vision.clear)
        with (patch("agent.persistent.connect", AsyncMock(return_value=actions)),
              patch("agent.visual.connect", AsyncMock(return_value=pixels))):
            async with aclosing(model.window()) as window:
                for identity in (11, 11, 22):
                    stream = window.stream("rules", "now", [image], prefix="", identities=[identity])
                    self.assertEqual([chunk async for chunk in stream], [])
                    self.assertEqual(window.diagnostics["jpeg_bytes_sent"], 0)
        pixels.send.assert_awaited_once()
        key, decoded = visual.unpack(b"".join(pixels.send.await_args.args[0]))
        self.assertEqual((key, decoded.tobytes()), (image.digest, image.data))
        first, unchanged, moved = [json.loads(call.args[0]) for call in actions.send.await_args_list]
        self.assertEqual(first["images"], [key])
        self.assertEqual(unchanged["images"], [None])
        self.assertEqual(moved["images"], [key])
        self.assertEqual((first["vision"], moved["vision"]), ("channel", "channel"))


@dataclass(frozen=True)
class Span:
    offset: int
    length: int


class PatchTests(unittest.IsolatedAsyncioTestCase):
    sentinel = 129264

    def setUp(self):
        def mm_input(tokens, features, hashes, positions):
            return dict(prompt_token_ids=tokens, mm_kwargs=features,
                        mm_hashes=hashes, mm_placeholders=positions)

        self.enterContext(patch.dict(sys.modules, {
            "vllm.inputs.engine": SimpleNamespace(mm_input=mm_input),
            "vllm.multimodal.inputs": SimpleNamespace(MultiModalKwargsItems=dict),
            "vllm.models.deepseek_v41.common.mm_preprocess": SimpleNamespace(
                IMAGE_SENTINEL_BASE_ID=self.sentinel),
        }))

    def prepared(self, length):
        return dict(prompt_token_ids=[self.sentinel] * length,
                    mm_kwargs={"image": [object()]}, mm_hashes={"image": ["native-hash"]},
                    mm_placeholders={"image": [Span(0, length)]})

    async def test_prepare_and_relocate_single_span_without_polluting_sender_cache(self):
        original = self.prepared(4)
        process = AsyncMock(return_value=original)
        image = Image.new("RGB", (2, 2))
        item = await visual.Patches.create(SimpleNamespace(process_for_engine_async=process), image, "a")
        self.assertEqual(process.await_args.args[0], {
            "prompt_token_ids": [self.sentinel],
            "multi_modal_data": {"image": [image]},
            "multi_modal_uuids": {"image": ["freedive-patches-a"]},
        })
        self.assertTrue(process.await_args.kwargs["skip_mm_cache"])
        result = visual.assemble([0, 8, self.sentinel, 7], [item])
        self.assertEqual(result["prompt_token_ids"], [0, 8, *item.tokens, 7])
        self.assertEqual(result["mm_placeholders"]["image"], [Span(2, 4)])
        self.assertEqual(item.position, Span(0, 4))
        self.assertIs(result["mm_kwargs"]["image"][0], original["mm_kwargs"]["image"][0])
        self.assertEqual(result["mm_hashes"]["image"], ["native-hash"])
        self.assertTrue(result["skip_mm_cache"])

    async def test_invalid_standalone_spans_are_rejected(self):
        for span in (Span(1, 4), Span(0, 3)):
            prepared = self.prepared(4)
            prepared["mm_placeholders"]["image"] = [span]
            renderer = SimpleNamespace(process_for_engine_async=AsyncMock(return_value=prepared))
            with self.subTest(span=span), self.assertRaises(ValueError):
                await visual.Patches.create(renderer, Image.new("RGB", (2, 2)), "a")

    def test_second_span_offset_includes_first_expansion_and_intervening_text(self):
        a = visual.Patches([self.sentinel] * 4, "first", Span(0, 4), "a")
        b = visual.Patches([self.sentinel] * 6, "second", Span(0, 6), "b")
        result = visual.assemble([0, 8, self.sentinel, 10, 11, self.sentinel, 7], [a, b])
        self.assertEqual(result["prompt_token_ids"], [0, 8, *a.tokens, 10, 11, *b.tokens, 7])
        self.assertEqual(result["mm_placeholders"]["image"], [Span(2, 4), Span(8, 6)])
        self.assertEqual(result["mm_kwargs"]["image"], ["first", "second"])
        self.assertEqual(result["mm_hashes"]["image"], ["a", "b"])

    def test_missing_or_extra_image_sentinels_are_rejected(self):
        image = visual.Patches([self.sentinel] * 4, "first", Span(0, 4), "a")
        for ids in ([0, 8, 7], [0, 8, self.sentinel, self.sentinel, 7]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                visual.assemble(ids, [image])


class ImageSocket:
    """Hold the gateway acknowledgment until the test releases it."""

    def __init__(self, mode):
        self.mode = mode
        self.capacity = 4
        self.uploaded = []
        self.close_code = None
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.bad_digest = False

    async def send(self, fragments):
        key, _ = visual.unpack(b"".join(fragments))
        self.uploaded.append(key)
        self.started.set()

    async def recv(self):
        if not self.uploaded:
            return json.dumps(dict(owner=self.mode, capacity=self.capacity))
        await self.release.wait()
        return json.dumps(dict(key="bad" if self.bad_digest else self.uploaded[-1],
                               encode_ms=8 if self.mode == "embed" else 0))

    async def close(self):
        self.close_code = 1000


class OverlapTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.vision = SessionModel("http://localhost:8000/v1", "test", vision="overlap").vision
        self.addAsyncCleanup(self.vision.clear)
        self.embed = ImageSocket("embed")
        self.pixels = ImageSocket("pixels")
        self.red, self.green, self.blue = [RGB(Image.new("RGB", (2, 2), color))
                                         for color in ("red", "green", "blue")]

        async def connect(url, **kwargs):
            return {"embed": self.embed, "pixels": self.pixels}[url.split("?mode=")[1]]

        self.enterContext(patch("agent.visual.connect", connect))
        self.vision.begin([])

    async def hold_prediction(self, image):
        self.embed.started.clear()
        self.embed.release.clear()
        self.vision.offer(1, image)
        await asyncio.wait_for(self.embed.started.wait(), 1)

    async def test_only_newest_pending_image_per_display_is_encoded(self):
        await self.hold_prediction(self.red)
        self.vision.offer(1, self.green)
        self.vision.offer(1, self.blue)
        self.embed.release.set()
        await asyncio.wait_for(self.vision.task, 1)
        self.vision.finish(None)
        self.assertEqual(self.embed.uploaded, [self.red.digest, self.blue.digest])
        stats = {}
        self.assertEqual(await self.vision.select([self.blue], stats), "embed")
        self.assertEqual(stats["vision_superseded"], 1)
        self.assertEqual(stats["rgb_bytes_sent"], 0)
        self.assertEqual(self.pixels.uploaded, [])

    async def test_slow_prediction_does_not_delay_current_frame(self):
        await self.hold_prediction(self.red)
        self.vision.finish(None)
        owner = await asyncio.wait_for(self.vision.select([self.red], {}), 1)
        self.assertEqual(owner, "pixels")
        self.assertEqual(self.pixels.uploaded, [self.red.digest])
        self.assertFalse(self.vision.task.done())

    async def test_partial_hit_uses_pixels_for_all_changed_displays(self):
        self.vision.offer(1, self.red)
        await self.vision.task
        self.vision.finish(None)
        self.assertEqual(await self.vision.select([self.red, None, self.green], {}), "pixels")
        self.assertEqual(self.pixels.uploaded, [self.red.digest, self.green.digest])

    async def test_key_about_to_be_evicted_is_not_referenced(self):
        self.embed.capacity = 1
        self.vision.offer(1, self.red)
        await self.vision.task
        await self.hold_prediction(self.blue)
        self.vision.finish(None)
        self.assertEqual(await self.vision.select([self.red], {}), "pixels")

    async def test_referenced_image_survives_until_first_token(self):
        self.embed.capacity = 1
        self.vision.offer(1, self.red)
        await self.vision.task
        self.vision.finish(None)
        self.assertEqual(await self.vision.select([self.red], {}), "embed")
        self.vision.begin([self.red])
        self.vision.offer(1, self.green)
        await asyncio.sleep(0)
        self.assertEqual(self.embed.uploaded, [self.red.digest])
        self.vision.offer(1, self.blue)
        self.vision.consumed()
        await self.vision.task
        self.assertEqual(self.embed.uploaded, [self.red.digest, self.blue.digest])

    async def test_resume_releases_pre_pause_predictions_without_dropping_context(self):
        from agent.persistent import ActionSession
        model = self.vision.pixels.model
        session = ActionSession(model, None, "")
        session.window.used = 50
        await self.hold_prediction(self.red)
        self.vision.offer(1, self.blue)
        self.vision.finish(None)
        self.assertTrue(await session.resume())
        self.assertEqual(session.window.used, 50)
        self.assertIsNotNone(self.embed.close_code)
        self.assertFalse(self.vision.pending)
        self.assertEqual(self.embed.uploaded, [self.red.digest])

    async def test_uploading_changed_display_preserves_both_requested_keys_in_full_ring(self):
        self.pixels.capacity = 2
        await self.vision.select([self.red, self.blue], {})
        # Inserting green evicts red, which the current observation also needs.
        self.assertEqual(await self.vision.select([self.red, self.green], {}), "pixels")
        self.assertEqual(set(self.vision.pixels.entries), {self.red.digest, self.green.digest})
        self.assertEqual(set(self.pixels.uploaded[-2:]), {self.red.digest, self.green.digest})

    async def test_corrupt_prediction_is_discarded_and_demand_still_works(self):
        self.embed.bad_digest = True
        with self.assertLogs(level="WARNING"):
            self.vision.offer(1, self.red)
            await self.vision.task
        self.vision.finish(None)
        self.assertIsNotNone(self.embed.close_code)
        stats = {}
        self.assertEqual(await self.vision.select([self.red], stats), "pixels")
        self.assertEqual(stats["vision_errors"], 1)
        self.assertEqual(self.pixels.uploaded, [self.red.digest])

    async def test_clear_cancels_upload_and_releases_both_rings(self):
        await self.vision.select([self.red], {})
        await self.hold_prediction(self.green)
        self.vision.offer(1, self.blue)
        task = self.vision.task
        await asyncio.wait_for(self.vision.clear(), 1)
        self.assertTrue(task.cancelled())
        self.assertIsNotNone(self.embed.close_code)
        self.assertIsNotNone(self.pixels.close_code)
        self.assertFalse(self.vision.generating)
        self.assertFalse(self.vision.pending)
        self.assertFalse(self.vision.prepared.entries)
        self.assertFalse(self.vision.pixels.entries)
        self.assertEqual(self.embed.uploaded, [self.green.digest])

    async def test_overlap_metric_excludes_time_before_language_decode(self):
        with patch("agent.visual.monotonic", return_value=10) as clock:
            await self.hold_prediction(self.blue)
            clock.return_value = 10.008
            self.embed.release.set()
            await self.vision.task
            self.vision.finish(10.002)
            stats = {}
            self.assertEqual(await self.vision.select([self.blue], stats), "embed")
        self.assertEqual(stats["vision_encode_ms"], 8)
        self.assertEqual(stats["vision_overlap_ms"], 6)
