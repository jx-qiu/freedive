"""Exercise the in-process vision path without a GPU, vLLM or a desktop."""

import asyncio
from dataclasses import dataclass
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from agent.persistent import WindowFull
from agent.vision import RGB
from agent.visual import VisualPipeline
from gateway import deepseek, visual
from gateway.pool import Embedding
from gateway.skydive_gateway import Engine


SENTINEL = 129264


@dataclass(frozen=True)
class Span:
    offset: int
    length: int


def vllm_stubs():
    def mm_input(tokens, features, hashes, positions):
        return dict(prompt_token_ids=tokens, mm_kwargs=features,
                    mm_hashes=hashes, mm_placeholders=positions)

    def tensor(values, *, dtype, device):
        if dtype != "int64" or device != "cpu":
            raise AssertionError("Expected CPU int64 metadata")
        return values

    return patch.dict(sys.modules, {
        "torch": SimpleNamespace(tensor=tensor, int64="int64"),
        "vllm.inputs.engine": SimpleNamespace(mm_input=mm_input),
        "vllm.multimodal.inputs": SimpleNamespace(
            MultiModalKwargsItems=dict, MultiModalKwargsItem=dict, PlaceholderRange=Span,
            MultiModalBatchedField=SimpleNamespace, MultiModalFieldElem=SimpleNamespace),
        "vllm.models.deepseek_v41.common.mm_preprocess": SimpleNamespace(
            IMAGE_SENTINEL_BASE_ID=SENTINEL, num_image_tokens=lambda h, w: h * (w + 1) + 2),
    })


def embedding(rows, cols):
    count = rows * (cols + 1) + 2
    # A tensor double without CPU copy or serialization methods.
    span = SimpleNamespace(shape=(count, 64), nbytes=count * 128)
    return Embedding(span, rows, cols, device=rows)


class DirectRendererTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(Image.Image, "save", side_effect=AssertionError("image encoded")))
        self.enterContext(patch("base64.b64encode", side_effect=AssertionError("base64 encoded")))
        self.engine = Engine.__new__(Engine)
        self.engine.adapter = deepseek
        self.engine.lease = SimpleNamespace(pool_id=23, publish=AsyncMock())
        self.template = Mock(side_effect=self.tokenize)
        self.engine.tokenizer = SimpleNamespace(
            apply_chat_template=self.template, bos_token_id=0, eos_token_id=1,
            convert_tokens_to_ids=lambda token: 8)
        self.process = AsyncMock(side_effect=lambda prompt, arrival, skip_mm_cache: prompt)
        renderer = SimpleNamespace(process_for_engine_async=self.process)
        self.engine.renderer = SimpleNamespace(online_renderer=SimpleNamespace(renderer=renderer))

    @staticmethod
    def tokenize(messages, *, image_order, **kwargs):
        parts = messages[-1]["content"]
        image_order.extend(range(sum(part["type"] == "input_image" for part in parts)))
        return [0, 8] + [SENTINEL] * len(image_order) + [5, 7]

    async def render(self, images, values, *, first=True):
        message = dict(system="rules", prefix="goal", prompt="now", images=images, vision=values)
        return await self.engine.render(message, first)

    async def test_template_gets_only_placeholders_but_renderer_gets_original_images(self):
        a, b = [RGB(Image.new("RGB", (2, 1), color)) for color in ("red", "blue")]
        with patch.object(Image, "frombytes", side_effect=AssertionError("reconstructed pixels")):
            prompt = await self.render([b.digest, None, a.digest], [b, a])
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
        self.assertEqual(prompt["prompt_token_ids"], [0, 8, SENTINEL, SENTINEL, 5, 7])
        first, second = prompt["multi_modal_data"]["image"]
        self.assertIs(first, b.native)
        self.assertIs(second, a.native)
        self.assertEqual(prompt["multi_modal_uuids"]["image"],
                         ["freedive-pixels-" + b.digest, "freedive-pixels-" + a.digest])

    async def test_plan_and_summary_use_native_text_only_template(self):
        prompt = await self.engine.render(dict(system="rules", prefix="", prompt="goal",
                                               images=[], vision=[]), first=True)
        self.template.assert_called_once_with([
            {"role": "system", "content": "rules"},
            {"role": "user", "content": [{"type": "input_text", "text": "goal"}]},
        ], tokenize=True, image_order=[], thinking=False, enable_thinking=False,
           reasoning_effort="none", add_generation_prompt=True)
        self.assertEqual(prompt, {"prompt_token_ids": [0, 8, 5, 7]})

    async def test_replace_bos_without_moving_visual_placeholders(self):
        original = {"prompt_token_ids": [0, 8, 5, 7], "mm_placeholders": {"image": [2]}}
        self.process.side_effect = None
        self.process.return_value = original
        # Three displays (one unchanged), a detail and a historical image.
        image = RGB(Image.new("RGB", (2, 2)))
        prompt = await self.render([None] + [image.digest] * 4, [image] * 4, first=False)
        parts = self.template.call_args.args[0][0]["content"]
        self.assertIn("Image 1 unchanged", parts[1]["text"])
        self.assertEqual([part["type"] for part in parts].count("input_image"), 4)
        self.assertIn("Image 5:", parts[-3]["text"])
        self.assertEqual(prompt["prompt_token_ids"], [1, 8, 5, 7])
        self.assertEqual(prompt["mm_placeholders"], original["mm_placeholders"])
        self.assertEqual(original["prompt_token_ids"][0], 0)

    async def test_gpu_descriptors_preserve_slot_order_and_native_token_spans(self):
        a, b = embedding(1, 3), embedding(3, 4)
        self.engine.lease.publish.return_value = [0, 4096, 0]
        with vllm_stubs():
            prompt = await self.render([None, "b", "a", "b"], [b, a, b], first=False)
        self.engine.lease.publish.assert_awaited_once_with(["b", "a", "b"], [b, a, b])
        self.process.assert_not_awaited()
        self.assertEqual([m["role"] for m in self.template.call_args.args[0]], ["user"])
        self.assertEqual(prompt["prompt_token_ids"], [1, 8] + [SENTINEL] * 40 + [5, 7])
        self.assertEqual(prompt["mm_placeholders"]["image"], [Span(2, 17), Span(19, 6), Span(25, 17)])
        self.assertEqual(prompt["mm_hashes"]["image"],
                         ["freedive-ipc-b", "freedive-ipc-a", "freedive-ipc-b"])
        self.assertTrue(prompt["skip_mm_cache"])
        features = prompt["mm_kwargs"]["image"]
        self.assertEqual([f["freedive_gpu"].data for f in features],
                         [(23, 0, 17), (23, 4096, 6), (23, 0, 17)])
        self.assertEqual([f["llm_grid"].data for f in features], [(3, 4), (1, 3), (3, 4)])
        for feature in features:
            self.assertEqual(set(feature), {"freedive_gpu", "llm_grid"})
            for value in feature.values():
                self.assertTrue(value.field.keep_on_cpu)
                self.assertTrue(value.skip_mm_cache)
        self.assertEqual(self.engine.transfer, {"vision_devices": [3, 1, 3],
                                                "gpu_embedding_bytes": 40 * 128,
                                                "gpu_descriptor_bytes": 120})
        await self.render([None], [], first=False)
        self.assertEqual(self.engine.transfer, {})

    async def test_full_pool_requests_rotation_without_a_host_copy(self):
        self.engine.lease.publish.return_value = None
        with self.assertRaises(WindowFull):
            await self.render(["b", None, "a"], [embedding(1, 3), embedding(2, 3)])
        self.process.assert_not_awaited()

    async def test_gpu_span_must_match_grid(self):
        bad = embedding(1, 3)
        bad.span.shape = (5, 64)
        self.engine.lease.publish.return_value = [0]
        with vllm_stubs(), self.assertRaisesRegex(ValueError, "image grid"):
            await self.render(["a"], [bad])
        self.process.assert_not_awaited()

    async def test_reordered_or_dropped_image_markers_never_reach_engine(self):
        for order in ([1, 0], [0], [0, 0]):
            self.template.side_effect = lambda messages, **kw: kw["image_order"].extend(order)
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "image order"):
                await self.render(["a", "b"], [{}, {}])
        self.process.assert_not_awaited()

    async def test_missing_prepared_slot_never_reaches_engine(self):
        with self.assertRaisesRegex(ValueError, "image order"):
            await self.render(["a", None, "b"], [{}])
        self.process.assert_not_awaited()

    async def test_unchanged_images_only_render_text(self):
        prompt = await self.render([None], [], first=False)
        self.assertNotIn("multi_modal_data", prompt)
        self.assertNotIn("multi_modal_uuids", prompt)


class PatchTests(unittest.IsolatedAsyncioTestCase):
    sentinel = SENTINEL

    def setUp(self):
        self.enterContext(vllm_stubs())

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


def device_state(count):
    return SimpleNamespace(
        engine_client=SimpleNamespace(model_config=SimpleNamespace(model="checkpoint")),
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(world_size=count)),
        freedive_pool=object())


class BackendTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.card = RGB(Image.new("RGB", (2, 1), "blue"))

    async def test_pixels_mode_never_launches_work_and_preserves_objects(self):
        vision = visual.pipeline(None, "pixels")
        vision.begin([])
        vision.offer(1, self.card)
        self.assertIsNone(vision.task)
        vision.finish(None)
        stats = {}
        item, = await vision.select([None, self.card], stats)
        self.assertIs(item, self.card)
        self.assertEqual(stats["vision_path"], "pixels")
        self.assertEqual(await vision.select([None], stats), [])
        self.assertEqual(stats["vision_path"], "unchanged")

    async def test_cpu_pipeline_uses_native_renderer_and_image(self):
        renderer = object()
        service = SimpleNamespace(online_renderer=SimpleNamespace(renderer=renderer))
        pipeline = visual.pipeline(SimpleNamespace(openai_serving_responses=service), "prepare")
        pipeline.begin([])
        with patch.object(visual.Patches, "create", new_callable=AsyncMock) as create:
            pipeline.offer(1, self.card)
            await pipeline.task
        create.assert_awaited_once_with(renderer, self.card.native, self.card.digest)
        pipeline.finish(None)
        stats = {}
        item, = await pipeline.select([self.card], stats)
        self.assertIs(item, create.return_value)
        self.assertEqual(stats["vision_path"], "patch")
        self.assertEqual(stats["vision_encode_ms"], 0)
        fresh = RGB(Image.new("RGB", (2, 1), "red"))
        first, second = await pipeline.select([self.card, None, fresh], stats)
        self.assertIs(first, self.card)
        self.assertIs(second, fresh)
        self.assertEqual(stats["vision_path"], "pixels")
        self.assertEqual(stats["vision_ready"], 0)

    async def test_gpu_tower_receives_original_image_off_loop(self):
        thread = threading.get_ident()
        worker = []
        result = embedding(1, 3)

        def encode(image):
            worker.append((threading.get_ident(), image))
            return result

        state = device_state(1)
        tower = Mock(return_value=SimpleNamespace(encode=encode))
        with (patch.dict(sys.modules, {"gateway.tower": SimpleNamespace(Tower=tower)}),
              patch.dict("os.environ", FREEDIVE_VISION_DEVICE="0")):
            async with visual.encoder_pool(state):
                pipeline = visual.pipeline(state, "overlap")
                pipeline.begin([])
                pipeline.offer(1, self.card)
                await asyncio.wait_for(pipeline.task, 2)
        tower.assert_called_once_with("checkpoint", 0, 0)
        self.assertNotEqual(worker[0][0], thread)
        self.assertIs(worker[0][1], self.card.native)
        pipeline.finish(None)
        stats = {}
        item, = await pipeline.select([self.card], stats)
        self.assertIs(item.span, result.span)
        self.assertEqual(stats["vision_path"], "embed")

    async def test_all_replicas_shared_across_sessions_with_ordered_results(self):
        state = device_state(8)
        gate = threading.Barrier(8, timeout=3)
        loaded = []

        class Replica:
            def __init__(self, model, device, hub):
                self.device = device
                self.thread = threading.get_ident()
                loaded.append((device, hub))

            def encode(self, value):
                if self.thread != threading.get_ident():
                    raise AssertionError("Replica moved to a different worker thread")
                gate.wait()
                return self.device, value

        with (patch.dict(sys.modules, {"gateway.tower": SimpleNamespace(Tower=Replica)}),
              patch.dict("os.environ", FREEDIVE_VISION_DEVICE="3")):
            async with visual.encoder_pool(state):
                clients = [visual.pipeline(state, "overlap") for _ in range(4)]
                # Equal image identities in different sessions must not share results.
                frames = [SimpleNamespace(native=i, digest=str(i % 4)) for i in range(16)]
                groups = await asyncio.gather(*(client.select(frames[i * 4:i * 4 + 4], {})
                                                for i, client in enumerate(clients)))
                items = [item for group in groups for item in group]
                self.assertEqual([v for _, v in items], list(range(16)))
                self.assertEqual(sorted(d for d, _ in items), sorted(list(range(8)) * 2))
        self.assertEqual(sorted(loaded), [(i, 3) for i in range(8)])
        self.assertIsNone(state.freedive_encode)

    async def test_cancelled_request_releases_worker_only_on_completion(self):
        state = device_state(2)
        start = threading.Event()
        release = threading.Event()

        def replica(model, device, hub):
            def encode(value):
                if value == "block":
                    start.set()
                    release.wait(3)
                if value == "fail":
                    raise ValueError("test error")
                return device
            return SimpleNamespace(encode=encode)

        with patch.dict(sys.modules, {"gateway.tower": SimpleNamespace(Tower=replica)}):
            async with visual.encoder_pool(state):
                task = asyncio.create_task(state.freedive_encode("block"))
                try:
                    self.assertTrue(await asyncio.to_thread(start.wait, 2))
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    with self.assertRaises(ValueError):
                        await state.freedive_encode("fail")
                    next_device, _ = await asyncio.wait_for(state.freedive_encode("next"), 1)
                    self.assertEqual(next_device, 1)
                finally:
                    release.set()


class OverlapTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.calls = []
        self.red, self.green, self.blue = [RGB(Image.new("RGB", (2, 2), color))
                                         for color in ("red", "green", "blue")]

        async def encode(image):
            self.calls.append(image)
            self.started.set()
            await self.release.wait()
            return {"image_digest": image.digest}, 8

        self.vision = VisualPipeline("overlap", encode)
        self.addAsyncCleanup(self.vision.clear)
        self.vision.begin([])

    async def hold_prediction(self, image):
        self.started.clear()
        self.release.clear()
        self.vision.offer(1, image)
        await asyncio.wait_for(self.started.wait(), 1)

    async def test_only_newest_pending_image_per_display_is_encoded(self):
        await self.hold_prediction(self.red)
        self.vision.offer(1, self.green)
        self.vision.offer(1, self.blue)
        self.release.set()
        await asyncio.wait_for(self.vision.task, 1)
        self.vision.finish(None)
        self.assertEqual(self.calls, [self.red, self.blue])
        stats = {}
        self.assertEqual(await self.vision.select([self.blue], stats), [{"image_digest": self.blue.digest}])
        self.assertEqual(stats["vision_superseded"], 1)
        self.assertEqual(stats["speculative_bytes"], self.red.nbytes + self.blue.nbytes)

    async def test_duplicate_candidates_share_work_and_preserve_display_order(self):
        self.vision.offer(1, self.red)
        self.vision.offer(2, self.red)
        self.vision.offer(3, self.green)
        await self.vision.task
        self.vision.finish(None)
        self.assertEqual(self.calls, [self.red, self.green])
        stats = {}
        green, red, other = await self.vision.select([self.green, None, self.red, self.red], stats)
        self.assertIs(red, other)
        self.assertEqual([green["image_digest"], red["image_digest"]], [self.green.digest, self.red.digest])
        self.assertEqual(stats["vision_ready"], 3)
        self.assertEqual(stats["vision_encode_ms"], 16)

    async def test_selection_joins_running_prediction_and_counts_only_actual_overlap(self):
        stats = {}
        with patch("agent.visual.monotonic", return_value=10) as clock:
            await self.hold_prediction(self.red)
            clock.return_value = 10.005
            self.vision.finish(10.002)
            selecting = asyncio.create_task(self.vision.select([self.red], stats))
            await asyncio.sleep(0)
            self.assertFalse(selecting.done())
            clock.return_value = 10.008
            self.release.set()
            value, = await asyncio.wait_for(selecting, 1)
        self.assertEqual(value, {"image_digest": self.red.digest})
        self.assertEqual(self.calls, [self.red])
        self.assertEqual(stats["vision_ready"], 0)
        self.assertEqual(stats["vision_overlap_ms"], 3)
        self.assertEqual(stats["vision_wait_ms"], 3)
        self.assertEqual(stats["speculative_bytes"], self.red.nbytes)

    async def test_cancelled_selection_keeps_running_prediction(self):
        await self.hold_prediction(self.red)
        self.vision.finish(None)
        self.started.clear()
        selecting = asyncio.create_task(self.vision.select([self.red, self.green], {}))
        await asyncio.wait_for(self.started.wait(), 1)
        selecting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await selecting
        self.assertEqual(list(self.vision.inflight), [self.red.digest])
        self.release.set()
        await asyncio.wait_for(self.vision.task, 1)
        await self.vision.select([self.red], {})
        self.assertEqual(self.calls, [self.red, self.green])
        self.assertNotIn(self.green.digest, self.vision.prepared)

    async def test_misses_run_together_while_joining_a_prediction_in_prompt_order(self):
        await self.hold_prediction(self.red)
        self.vision.finish(None)
        green = asyncio.Event()
        blue = asyncio.Event()

        async def encode(image):
            self.calls.append(image)
            if image is self.green:
                green.set()
                await blue.wait()
            else:
                await green.wait()
                blue.set()
            return {"image_digest": image.digest}, 8

        self.vision.prepare = encode
        stats = {}
        slots = [self.red, self.green, None, self.blue, self.green]
        selecting = asyncio.create_task(self.vision.select(slots, stats))
        await asyncio.wait_for(blue.wait(), 1)
        self.assertFalse(selecting.done())
        self.release.set()
        results = await asyncio.wait_for(selecting, 1)
        self.assertEqual([r["image_digest"] for r in results], [i.digest for i in slots if i])
        self.assertIs(results[1], results[3])
        self.assertCountEqual(self.calls, [self.red, self.green, self.blue])
        self.assertEqual(stats["vision_encode_ms"], 24)
        self.assertFalse(self.vision.inflight)

    async def test_failed_selection_cancels_sibling_misses_but_keeps_shared_prediction(self):
        await self.hold_prediction(self.red)
        self.vision.finish(None)
        green = asyncio.Event()
        cancelled = asyncio.Event()

        async def encode(image):
            if image is self.blue:
                await green.wait()
                raise ValueError("private screen data")
            green.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        self.vision.prepare = encode
        with self.assertRaisesRegex(RuntimeError, r"^Visual encoding failed \(ValueError\)$"):
            await asyncio.wait_for(self.vision.select([self.red, self.green, self.blue], {}), 1)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(list(self.vision.inflight), [self.red.digest])
        self.release.set()
        await asyncio.wait_for(self.vision.task, 1)
        self.assertIn(self.red.digest, self.vision.prepared)

    async def test_cold_and_partial_hits_use_one_embedding_per_unique_image(self):
        self.vision.offer(1, self.red)
        await self.vision.task
        self.vision.finish(None)
        stats = {}
        first, second, third = await self.vision.select([self.green, None, self.red, self.green], stats)
        self.assertIs(first, third)
        self.assertEqual([first["image_digest"], second["image_digest"]], [self.green.digest, self.red.digest])
        self.assertEqual(self.calls, [self.red, self.green])
        self.assertEqual(stats["vision_ready"], 1)
        self.assertEqual(stats["vision_path"], "embed")
        self.assertEqual(stats["vision_encode_ms"], 16)
        self.assertEqual(stats["speculative_bytes"], self.red.nbytes)
        await self.vision.select([self.green, self.red], stats)
        self.assertEqual(stats["vision_ready"], 2)
        self.assertEqual(stats["speculative_bytes"], 0)
        self.assertEqual(self.calls, [self.red, self.green])

    async def test_selection_survives_eviction_without_stalling_next_prediction(self):
        self.vision.offer(1, self.red)
        await self.vision.task
        await self.hold_prediction(self.green)
        value, = await self.vision.select([self.red], {})
        self.release.set()
        await self.vision.task
        for n in range(15):
            self.vision.offer(1, RGB(Image.new("RGB", (1, 1), (n, 0, 0))))
            await self.vision.task
        self.assertEqual(len(self.vision.prepared), 16)
        self.assertEqual(value, {"image_digest": self.red.digest})
        self.assertNotIn(self.red.digest, self.vision.prepared)
        again, = await self.vision.select([self.red], {})
        self.assertEqual(again, value)
        self.assertIsNot(again, value)
        self.assertEqual(len(self.vision.prepared), 16)

    async def test_selection_pins_all_hits_before_a_miss_can_evict_them(self):
        self.vision.capacity = 1
        red, = await self.vision.select([self.red], {})
        _, hit = await self.vision.select([self.green, self.red], {})
        self.assertIs(hit, red)
        self.assertEqual(self.calls, [self.red, self.green])
        self.assertEqual(list(self.vision.prepared), [self.green.digest])

    async def test_partial_miss_does_not_repeat_an_inflight_prediction_after_eviction(self):
        self.vision.capacity = 1
        await self.hold_prediction(self.red)
        self.vision.finish(None)
        # Let both encodes reach the gate so red finishes first and green evicts it.
        self.started.clear()
        selecting = asyncio.create_task(self.vision.select([self.green, self.red], {}))
        await asyncio.wait_for(self.started.wait(), 1)
        self.release.set()
        first, second = await asyncio.wait_for(selecting, 1)
        self.assertEqual([first["image_digest"], second["image_digest"]], [self.green.digest, self.red.digest])
        self.assertEqual(self.calls, [self.red, self.green])
        self.assertEqual(list(self.vision.prepared), [self.green.digest])

    async def test_predictions_are_private_to_each_session(self):
        self.vision.offer(1, self.red)
        await self.vision.task
        self.vision.finish(None)
        other = VisualPipeline("overlap", self.vision.prepare)
        stats = {}
        fresh, = await other.select([self.red], stats)
        self.assertEqual(stats["vision_ready"], 0)
        self.assertEqual(stats["vision_path"], "embed")
        original, = await self.vision.select([self.red], stats)
        self.assertEqual(stats["vision_ready"], 1)
        self.assertIsNot(fresh, original)
        self.assertEqual(self.calls, [self.red, self.red])

    async def test_failed_prediction_can_be_encoded_on_demand(self):
        original = self.vision.prepare
        self.vision.prepare = AsyncMock(side_effect=RuntimeError("mock failed encoder"))
        with self.assertLogs(level="WARNING"):
            self.vision.offer(1, self.red)
            await self.vision.task
        self.vision.finish(None)
        self.vision.prepare = original
        stats = {}
        red, = await self.vision.select([self.red], stats)
        self.assertEqual(red, {"image_digest": self.red.digest})
        self.assertEqual(stats["vision_errors"], 1)
        await self.vision.select([self.blue], stats)
        self.assertEqual(stats["vision_errors"], 0)

    async def test_required_encoding_failure_omits_backend_details(self):
        self.vision.prepare = AsyncMock(side_effect=ValueError("private screen data"))
        with self.assertRaisesRegex(RuntimeError, "^Visual encoding failed \\(ValueError\\)$"):
            await self.vision.select([self.red], {})
        self.assertFalse(self.vision.prepared)
        self.assertFalse(self.vision.inflight)

    async def test_clear_cancels_pending_work_and_discards_prepared_images(self):
        self.vision.offer(1, self.red)
        await self.vision.task
        await self.hold_prediction(self.green)
        self.vision.offer(1, self.blue)
        task = self.vision.task
        await asyncio.wait_for(self.vision.clear(), 1)
        self.assertTrue(task.cancelled())
        self.assertFalse(self.vision.generating)
        self.assertFalse(self.vision.pending)
        self.assertFalse(self.vision.prepared)
        self.assertFalse(self.vision.inflight)
        self.assertEqual(self.calls, [self.red, self.green])
        self.vision.begin([])
        self.release.set()
        await self.vision.select([self.red], {})
        self.assertEqual(self.calls, [self.red, self.green, self.red])

    async def test_clear_cancels_foreground_encoding(self):
        self.release.clear()
        selecting = asyncio.create_task(self.vision.select([self.red], {}))
        await asyncio.wait_for(self.started.wait(), 1)
        await asyncio.wait_for(self.vision.clear(), 1)
        with self.assertRaises(asyncio.CancelledError):
            await selecting
        self.assertFalse(self.vision.inflight)
        self.assertFalse(self.vision.prepared)

    async def test_overlap_metric_excludes_time_before_language_decode(self):
        with patch("agent.visual.monotonic", return_value=10) as clock:
            await self.hold_prediction(self.blue)
            clock.return_value = 10.008
            self.release.set()
            await self.vision.task
            self.vision.finish(10.002)
            stats = {}
            await self.vision.select([self.blue], stats)
        self.assertEqual(stats["vision_encode_ms"], 8)
        self.assertEqual(stats["vision_overlap_ms"], 6)
