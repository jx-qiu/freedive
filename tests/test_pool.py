"""GPU offset ownership and worker lifetime, using host-only doubles."""
import asyncio
from contextlib import aclosing
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from gateway.embedded import EmbeddedModel
from gateway.pool import Embedding, Lease, Pool, gpu_pool
from gateway.skydive_gateway import serve_session
from tests.test_persistent import FakeEngine


def image(rows=1, cols=1):
    count = rows * (cols + 1) + 2
    return Embedding(SimpleNamespace(shape=(count, 4), nbytes=count * 8), rows, cols, devices=(0,))


class PoolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.buffer = Mock(capacity=128, handle=b"abcdef")
        self.rpc = AsyncMock(return_value=[128, 128])
        self.client = SimpleNamespace(collective_rpc=self.rpc,
                                      model_config=Mock(get_inputs_embeds_size=lambda: 4))
        self.pool = Pool(self.client, self.buffer, None)

    async def test_same_window_reuses_offsets_but_other_windows_own_their_replay(self):
        x, y = image(), image()
        first, second = Lease(self.pool), Lease(self.pool)
        self.assertEqual(await first.publish(["x", "x"], [x, x]), [0, 0])
        self.assertEqual(await second.publish(["x"], [x]), [32])
        self.assertEqual(await first.publish(["y", "x"], [y, x]), [64, 0])
        self.assertEqual(await first.publish(["x"], [x]), [0])
        self.assertEqual(self.buffer.write.call_args_list,
                         [call(0, x.span), call(32, x.span), call(64, y.span)])
        self.rpc.assert_not_awaited()
        await first.aclose()
        self.assertEqual(self.pool.free, [(0, 32), (64, 64)])
        await second.aclose()
        self.assertEqual(self.pool.free, [(0, 128)])
        self.assertEqual(self.rpc.await_args_list, [call("freedive_fence")] * 2)

    async def test_overflow_is_atomic_and_does_not_wait_for_other_windows(self):
        async with aclosing(Lease(self.pool)) as lease:
            self.assertIsNone(await lease.publish(["tiny", "big"], [image(), image(4, 3)]))
            self.buffer.write.assert_not_called()
            self.assertEqual(await lease.publish(["full"], [image(2, 6)]), [0])
            self.assertIsNone(await lease.publish(["extra"], [image()]))
            self.assertEqual(await lease.publish(["full"], [image(2, 6)]), [0])
        self.assertEqual(self.pool.free, [(0, 128)])

    async def test_invalid_shape_and_empty_lease_never_touch_workers(self):
        async with aclosing(Lease(self.pool)) as lease:
            with self.assertRaises(ValueError):
                await lease.publish(["x"], [Embedding(image().span, 2, 3, devices=(0,))])
        self.buffer.write.assert_not_called()
        self.rpc.assert_not_awaited()

    async def test_cancellation_cannot_reuse_inflight_writes(self):
        started, finish = Event(), Event()
        self.addCleanup(finish.set)
        self.buffer.write.side_effect = lambda *_: (started.set(), finish.wait(5))
        lease = Lease(self.pool)
        write = asyncio.create_task(lease.publish(["x"], [image()]))
        self.assertTrue(await asyncio.to_thread(started.wait, 2))
        write.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await write
        close = asyncio.create_task(lease.aclose())
        await asyncio.sleep(0)
        self.rpc.assert_not_awaited()
        self.assertFalse(close.done())
        finish.set()
        await asyncio.wait_for(close, 2)
        self.buffer.fence.assert_called_once()
        self.assertEqual(self.pool.free, [(0, 128)])

    async def test_failed_fence_never_recycles_offsets(self):
        lease = Lease(self.pool)
        await lease.publish(["x"], [image()])
        self.rpc.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            await lease.aclose()
        self.assertEqual(self.pool.free, [(32, 96)])

    async def test_full_is_delivered_only_after_worker_reads_complete(self):
        engine = FakeEngine(["press a"])
        engine.lease = Lease(self.pool)
        await engine.lease.publish(["x"], [image()])
        incoming = asyncio.Queue()
        incoming.put_nowait({})
        incoming.put_nowait({"size": engine.limit})
        events = []

        async def send(event):
            if event["type"] == "full":
                self.assertTrue(engine.closed.is_set())
                self.assertEqual(self.pool.free, [(0, 128)])
            events.append(event["type"])

        await asyncio.wait_for(serve_session(engine, incoming, send), 2)
        self.assertEqual(events[-2:], ["end", "full"])

    async def test_cancellation_during_close_waits_for_worker_fence(self):
        engine = FakeEngine([])
        engine.lease = Lease(self.pool)
        await engine.lease.publish(["x"], [image()])
        started, finish = asyncio.Event(), asyncio.Event()

        async def fence(method):
            started.set()
            await finish.wait()
            return [32, 32]

        self.rpc.side_effect = fence
        incoming = asyncio.Queue()
        incoming.put_nowait({"size": engine.limit})
        task = asyncio.create_task(serve_session(engine, incoming, AsyncMock()))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.pool.free, [(0, 128)])

    async def test_abort_failure_retains_lease(self):
        engine = FakeEngine([])
        engine.lease = Lease(self.pool)
        await engine.lease.publish(["x"], [image()])
        engine.generate = Mock(return_value=SimpleNamespace(aclose=AsyncMock(side_effect=OSError)))
        incoming = asyncio.Queue()
        incoming.put_nowait({"size": engine.limit})
        with self.assertRaises(OSError):
            await serve_session(engine, incoming, AsyncMock())
        self.rpc.assert_not_awaited()
        self.assertEqual(self.pool.free, [(32, 96)])

    async def test_request_aborted_before_fence_and_metrics_propagated(self):
        engine = FakeEngine(["press a"])
        engine.lease = Lease(self.pool)
        engine.transfer = {"gpu_embedding_bytes": 32, "gpu_descriptor_bytes": 40}
        await engine.lease.publish(["x"], [image()])
        incoming = asyncio.Queue()
        incoming.put_nowait({})
        end = asyncio.Event()
        events = []

        async def send(event):
            events.append(event)
            if event["type"] == "end":
                end.set()

        closed_at_rpc = []
        self.rpc.side_effect = lambda _: closed_at_rpc.append(engine.closed.is_set())
        task = asyncio.create_task(serve_session(engine, incoming, send))
        await asyncio.wait_for(end.wait(), 2)
        self.assertEqual(events[-1]["transfer"], engine.transfer)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(closed_at_rpc, [True])
        self.assertEqual(self.pool.free, [(0, 128)])

    async def test_lifespan_maps_once_then_detaches_before_free(self):
        parallel = SimpleNamespace(worker_extension_cls="gateway.worker.VisionWorker", world_size=2)
        state = SimpleNamespace(engine_client=self.client,
                                vllm_config=SimpleNamespace(parallel_config=parallel))
        self.rpc.side_effect = [[1, 0], None]
        with (patch("gateway.pool.ExportedBuffer", return_value=self.buffer) as create,
              patch.dict("os.environ", FREEDIVE_VISION_DEVICE="3", FREEDIVE_GPU_BUFFER_MIB="8")):
            async with gpu_pool(state):
                create.assert_called_once_with(3, 8 << 20)
                self.rpc.assert_awaited_once_with("freedive_attach", args=(
                    self.buffer.handle.hex(), 8 << 20, state.freedive_pool.pool_id))
                self.buffer.close.assert_not_called()
        self.rpc.assert_awaited_with("freedive_detach")
        self.buffer.close.assert_called_once()
        self.assertIsNone(state.freedive_pool)
        for mode in ("demand", "overlap"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "worker-extension"):
                EmbeddedModel(state, mode)
