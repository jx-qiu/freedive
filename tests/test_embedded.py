"""Exercise the complete in-memory session boundary without vLLM or a GPU."""
import ast
import asyncio
from contextlib import aclosing, asynccontextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

from agent.persistent import GatewayError, WindowFull
from agent.vision import RGB
from gateway.embedded import EmbeddedModel, with_agent
from tests.test_persistent import FakeEngine


def state(model_type="deepseek_v41"):
    config = SimpleNamespace(served_model_name="test", hf_config=SimpleNamespace(model_type=model_type))
    parallel = SimpleNamespace(worker_extension_cls="")
    return SimpleNamespace(engine_client=SimpleNamespace(model_config=config),
                           vllm_config=SimpleNamespace(parallel_config=parallel),
                           freedive_pool=object())


class EmbeddedTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = EmbeddedModel(state(), "demand")
        self.span = object()
        self.model.vision.prepare = AsyncMock(return_value=(self.span, 3))
        self.addAsyncCleanup(self.model.vision.clear)
        self.window = await self.enterAsyncContext(aclosing(self.model.window()))
        self.engine = FakeEngine(["press a", "", "done blue"])
        self.engines = self.enterContext(patch("gateway.embedded.Engine", return_value=self.engine))
        self.frame = RGB(Image.new("RGB", (16, 20), "blue"))

    async def ask(self, image=None):
        stream = self.window.stream("rules", "now", [image or self.frame], prefix="", identities=[1])
        return "".join([delta async for delta in stream])

    async def test_identity_reuse_and_resume_without_serialization_or_sockets(self):
        forbidden = AssertionError("Serialized or opened a socket in the agent process")
        with (patch("socket.socket.connect", side_effect=forbidden),
              patch("base64.b64encode", side_effect=forbidden),
              patch("json.dumps", side_effect=forbidden),
              patch.object(Image.Image, "tobytes", side_effect=forbidden)):
            self.assertEqual(await self.ask(), "press a")
            self.assertEqual(self.window.diagnostics["backend"], "embedded")
            self.assertEqual(self.window.diagnostics["vision_path"], "embed")
            self.assertEqual(self.window.diagnostics["vision_ready"], 0)
            self.assertEqual(await self.ask(), "")
            self.assertEqual(self.window.diagnostics["vision_path"], "unchanged")
            self.assertTrue(await self.window.resume())
            self.assertEqual(await self.ask(), "done blue")
        a, b, c = self.engine.updates
        self.assertIs(a["vision"][0], self.span)
        self.assertEqual(b["vision"], [])
        self.assertEqual(b["images"], [None])
        self.assertIs(c["vision"][0], self.span)
        self.assertIsNone(c["system"])
        self.model.vision.prepare.assert_awaited_once_with(self.frame)
        self.engines.assert_called_once()

    async def test_demand_never_predicts_during_multiline_generation(self):
        vision = self.model.vision
        self.engine.script = iter(["press a\npress b"])
        with patch.object(vision, "begin", wraps=vision.begin) as begin:
            self.assertEqual(await self.ask(), "press a\npress b")
            begin.assert_not_called()
        self.assertIsNone(vision.last_decode)
        self.assertEqual(self.window.diagnostics["vision_mode"], "demand")
        self.assertEqual(self.window.diagnostics["vision_overlap_ms"], 0)
        self.assertEqual(self.window.diagnostics["speculative_bytes"], 0)

    async def test_only_speculate_after_a_complete_streamed_line(self):
        vision = self.model.vision
        vision.mode = "overlap"
        gate = asyncio.Queue()
        entered = asyncio.Queue()

        async def controlled():
            await self.engine.pending.get()
            for text in ("click 1 ", "4 5\npress", " a"):
                await entered.put(text)
                await gate.get()
                part = SimpleNamespace(text=text, token_ids=[1],
                                       finish_reason="stop" if text == " a" else None)
                yield SimpleNamespace(outputs=[part], finished=False)

        self.engine.generate = controlled
        reply = asyncio.create_task(self.ask())
        async with asyncio.timeout(2):
            for generating in (False, False, True):
                await entered.get()
                # Allow the embedded reader to consume the previous delta.
                await asyncio.sleep(0)
                self.assertEqual(vision.generating, generating)
                gate.put_nowait(None)
            self.assertEqual(await reply, "click 1 4 5\npress a")
        self.assertFalse(vision.generating)

    async def test_single_line_and_empty_turns_skip_speculation(self):
        vision = self.model.vision
        vision.mode = "overlap"
        with patch.object(vision, "begin", wraps=vision.begin) as begin:
            self.assertEqual(await self.ask(), "press a")
            self.assertEqual(await self.ask(), "")
            begin.assert_not_called()

    async def test_prepared_and_cold_images_both_pass_embedding_references(self):
        second = object()
        vision = self.model.vision
        vision.prepare.side_effect = [(self.span, 3), (second, 7)]
        await vision.select([self.frame], {})
        await self.ask()
        self.assertEqual(self.window.diagnostics["vision_path"], "embed")
        self.assertEqual(self.window.diagnostics["vision_ready"], 1)
        self.assertIs(self.engine.updates[-1]["vision"][0], self.span)
        fresh = RGB(Image.new("RGB", self.frame.size, "red"))
        await self.ask(fresh)
        self.assertIs(self.engine.updates[-1]["vision"][0], second)
        self.assertEqual(self.window.diagnostics["vision_path"], "embed")
        self.assertEqual(self.window.diagnostics["vision_ready"], 0)

    async def test_text_window_and_full_context_use_the_same_session_protocol(self):
        plan = FakeEngine(["the plan"])
        self.engines.side_effect = [plan, self.engine]
        metrics = []
        self.assertEqual(await self.model.complete("plan", "goal", metrics=metrics), "the plan")
        self.assertTrue(plan.closed.is_set())
        self.assertEqual(metrics[0]["backend"], "embedded")
        self.assertEqual(plan.updates[0]["vision"], [])
        self.engine.limit = 40
        await self.ask()
        with self.assertRaises(WindowFull):
            await self.ask()
        self.assertTrue(self.engine.closed.is_set())
        self.assertTrue(self.engine.pending.empty())

    async def test_engine_failure_wakes_reader_and_invalidates_paused_window(self):
        self.engine.render = AsyncMock(side_effect=ValueError("sensitive data"))
        with self.assertLogs(level="WARNING") as logs, self.assertRaises(GatewayError) as raised:
            await asyncio.wait_for(self.ask(), 1)
        self.assertNotIn("sensitive data", str(raised.exception) + str(logs.output))
        self.assertFalse(await self.window.resume())
        self.engines.assert_called_once()

    async def test_pool_pressure_rotates_a_live_window_after_release(self):
        await self.ask()
        self.engine.render = AsyncMock(side_effect=WindowFull)
        with self.assertRaises(WindowFull):
            await self.ask(RGB(Image.new("RGB", self.frame.size, "green")))
        self.assertTrue(self.window.diagnostics["gpu_buffer_full"])
        self.engine.lease.aclose.assert_awaited_once()
        self.assertTrue(self.engine.closed.is_set())

    async def test_oversized_initial_frame_reports_the_gpu_limit(self):
        self.engine.render = AsyncMock(side_effect=WindowFull)
        with self.assertRaisesRegex(GatewayError, "FREEDIVE_GPU_BUFFER_MIB"):
            await self.ask()
        self.assertTrue(self.window.diagnostics["gpu_buffer_full"])
        self.engine.lease.aclose.assert_awaited_once()

    async def test_foreground_encoding_failure_allows_a_fresh_window_on_resume(self):
        self.model.vision.prepare.side_effect = ValueError("private screen data")
        with self.assertRaises(GatewayError) as raised:
            await self.ask()
        self.assertEqual(str(raised.exception), "Visual encoding failed (ValueError)")
        self.assertFalse(self.engine.updates)
        self.assertFalse(await self.window.resume())
        self.assertIsNone(self.window.channel)

    async def test_close_during_prefill_cancels_the_engine_task(self):
        started = asyncio.Event()
        closed = asyncio.Event()

        async def stalled():
            try:
                await self.engine.pending.get()
                started.set()
                yield await asyncio.Future()
            finally:
                closed.set()

        self.engine.generate = stalled
        turn = asyncio.create_task(self.ask())
        await asyncio.wait_for(started.wait(), 1)
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        await asyncio.wait_for(self.window.aclose(), 1)
        self.assertTrue(closed.is_set())

    async def test_agent_runs_inside_the_original_application_lifetime(self):
        order = []

        @asynccontextmanager
        async def original(app):
            app.state = state()
            app.state.vllm_config.parallel_config.worker_extension_cls = "gateway.worker.VisionWorker"
            order.append("model ready")
            yield {"retained": True}
            order.append("model down")

        @asynccontextmanager
        async def agent(factory, *, default_vision):
            self.assertEqual(default_vision, "demand")
            for mode in (default_vision, "overlap"):
                model = factory(mode)
                self.assertEqual(model.model, "test")
                self.assertIsNotNone(model.video_decoder)
                self.assertEqual(model.vision.speculative, mode == "overlap")
            for mode in ("pixels", "prepare"):
                with self.assertRaisesRegex(ValueError, mode):
                    factory(mode)
            order.append("agent ready")
            yield
            order.append("agent down")

        with (patch("gateway.embedded.serve", agent),
              patch("gateway.embedded.gpu_pool", return_value=nullcontext()),
              patch("gateway.embedded.encoder_pool", return_value=nullcontext())):
            async with with_agent(original)(SimpleNamespace()) as values:
                self.assertEqual(values, {"retained": True})
        self.assertEqual(order, ["model ready", "agent ready", "agent down", "model down"])

    async def test_deepseek_requires_worker_extension_before_starting_server(self):
        @asynccontextmanager
        async def original(app):
            yield

        with self.assertRaisesRegex(ValueError, "worker-extension"):
            async with with_agent(original)(SimpleNamespace(state=state())):
                self.fail("Unexpected server startup")

    async def test_hy4_defaults_to_pixels_and_rejects_deepseek_vision_modes(self):
        app = SimpleNamespace(state=state("hy_v4_flash_vl"))

        @asynccontextmanager
        async def original(app):
            yield

        @asynccontextmanager
        async def agent(factory, *, default_vision):
            self.assertEqual(default_vision, "pixels")
            self.assertEqual(factory(default_vision).vision.mode, "pixels")
            for mode in ("prepare", "demand", "overlap"):
                with self.assertRaisesRegex(ValueError, mode):
                    factory(mode)
            yield

        with patch("gateway.embedded.serve", agent):
            async with with_agent(original)(app):
                self.assertEqual(app.state.freedive_adapter.MODEL_TYPE, "hy_v4_flash_vl")
            app.state.vllm_config.parallel_config.worker_extension_cls = "gateway.worker.VisionWorker"
            with self.assertRaisesRegex(ValueError, "VisionWorker"):
                async with with_agent(original)(app):
                    self.fail("Unexpected GPU worker startup")


class PackageTests(unittest.TestCase):
    def test_agent_and_transport_never_import_the_model_backend(self):
        root = Path(__file__).resolve().parents[1]
        for directory in ("agent", "transport", "server"):
            for file in (root / directory).glob("*.py"):
                imports = set()
                for node in ast.walk(ast.parse(file.read_text())):
                    if isinstance(node, ast.Import):
                        imports.update(a.name.split(".")[0] for a in node.names)
                    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                        imports.add(node.module.split(".")[0])
                self.assertFalse(imports & {"vllm", "torch", "gateway"}, str(file))
