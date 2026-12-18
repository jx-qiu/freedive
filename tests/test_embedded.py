"""Exercise the complete in-memory session boundary without vLLM or a GPU."""
import ast
import asyncio
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

from agent.persistent import GatewayError, WindowFull
from agent.vision import RGB
from gateway.embedded import EmbeddedModel, with_agent
from tests.test_persistent import FakeEngine


def state():
    config = SimpleNamespace(served_model_name="test")
    parallel = SimpleNamespace(worker_extension_cls="")
    return SimpleNamespace(engine_client=SimpleNamespace(model_config=config),
                           vllm_config=SimpleNamespace(parallel_config=parallel),
                           freedive_pool=object())


class EmbeddedTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = EmbeddedModel(state(), "overlap")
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
            self.assertEqual(self.window.diagnostics["vision_path"], "pixels")
            self.assertEqual(await self.ask(), "")
            self.assertEqual(self.window.diagnostics["vision_path"], "unchanged")
            self.assertTrue(await self.window.resume())
            self.assertEqual(await self.ask(), "done blue")
        a, b, c = self.engine.updates
        self.assertIs(a["vision"][0], self.frame)
        self.assertEqual(b["vision"], [])
        self.assertEqual(b["images"], [None])
        self.assertIs(c["vision"][0], self.frame)
        self.assertIsNone(c["system"])
        self.engines.assert_called_once()

    async def test_embeddings_and_fresh_rgb_keep_their_own_references(self):
        value = object()
        vision = self.model.vision
        vision.prepare = AsyncMock(return_value=(value, 3))
        vision.begin([])
        vision.offer(1, self.frame)
        await vision.task
        vision.finish(None)
        await self.ask()
        self.assertEqual(self.window.diagnostics["vision_path"], "embed")
        self.assertIs(self.engine.updates[-1]["vision"][0], value)
        fresh = RGB(Image.new("RGB", self.frame.size, "red"))
        await self.ask(fresh)
        self.assertIs(self.engine.updates[-1]["vision"][0], fresh)
        self.assertEqual(self.window.diagnostics["vision_path"], "pixels")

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
            order.append("model ready")
            yield {"retained": True}
            order.append("model down")

        @asynccontextmanager
        async def agent(factory):
            self.assertEqual(factory("pixels").model, "test")
            order.append("agent ready")
            yield
            order.append("agent down")

        with patch("gateway.embedded.serve", agent):
            async with with_agent(original)(SimpleNamespace()) as values:
                self.assertEqual(values, {"retained": True})
        self.assertEqual(order, ["model ready", "agent ready", "agent down", "model down"])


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
