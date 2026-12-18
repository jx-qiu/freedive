"""Exercise the vLLM extension without a worker process or a CUDA device."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from gateway.worker import VisionWorker


def field(*values, dtype="int64", cpu=True):
    return SimpleNamespace(data=SimpleNamespace(
        shape=(len(values),), dtype=dtype, is_cpu=cpu, tolist=lambda: list(values)))


def image(offset):
    return "image", {"freedive_gpu": field(17, offset, 10), "llm_grid": field(2, 3)}


class VisionWorkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(sys.modules, torch=SimpleNamespace(
            int64="int64", bfloat16="bf16")))
        self.import_buffer = self.enterContext(patch("gateway.cuda_ipc.ImportedBuffer"))
        self.buffer = self.import_buffer.return_value
        self.buffer.read.side_effect = lambda offset, rows, width: SimpleNamespace(
            offset=offset, nbytes=rows * width * 2)
        self.original = Mock(side_effect=lambda items: [item["value"] for _, item in items])
        self.runner = SimpleNamespace(hidden_size=5120, dtype="bf16", execute_mm_encoder=self.original)
        self.worker = VisionWorker()
        self.worker.rank = 4
        self.worker.model_runner = SimpleNamespace(model_state=SimpleNamespace(
            encoder_runner=self.runner))

    def attach(self):
        self.assertEqual(self.worker.freedive_attach("abcd", 409600, 17), 4)
        self.import_buffer.assert_called_once_with(b"\xab\xcd", 409600)

    def test_mixed_batches_preserve_encoder_cache_order(self):
        self.attach()
        first = ("audio", {"value": "a"})
        last = ("image", {"value": "b"})
        outputs = self.runner.execute_mm_encoder([first, image(0), last, image(102400)])
        self.assertEqual([outputs[0], outputs[1].offset, outputs[2], outputs[3].offset],
                         ["a", 0, "b", 102400])
        self.original.assert_called_once_with([first, last])
        self.assertEqual(self.buffer.read.call_args_list,
                         [call(0, 10, 5120), call(102400, 10, 5120)])

    def test_replay_reads_fresh_worker_storage_and_fence_counts_bytes(self):
        self.attach()
        batch = [image(0)]
        first, = self.runner.execute_mm_encoder(batch)
        self.buffer.fence.assert_not_called()
        self.assertEqual(self.worker.freedive_fence(), 102400)
        second, = self.runner.execute_mm_encoder(batch)
        self.assertIsNot(first, second)
        self.assertEqual(self.worker.freedive_fence(), 204800)
        self.assertEqual(self.buffer.fence.call_count, 2)
        self.original.assert_not_called()

    def test_ordinary_batches_pass_through_and_detach_restores_encoder(self):
        self.attach()
        batch = [("image", {"value": "pixels"})]
        self.assertEqual(self.runner.execute_mm_encoder(batch), ["pixels"])
        self.assertIs(self.original.call_args.args[0], batch)
        self.buffer.read.assert_not_called()
        self.worker.freedive_detach()
        self.worker.destroy_worker_extension()
        self.buffer.close.assert_called_once_with()
        self.assertIs(self.runner.execute_mm_encoder, self.original)
        self.assertEqual(self.worker.freedive_fence(), 0)

    def test_duplicate_attach_cannot_replace_a_live_mapping(self):
        self.attach()
        with self.assertRaisesRegex(RuntimeError, "already attached"):
            self.worker.freedive_attach("4321", 819200, 18)
        self.import_buffer.assert_called_once()
        self.worker.destroy_worker_extension()
        self.buffer.close.assert_called_once_with()

    def test_invalid_descriptors_never_read_gpu_memory(self):
        self.attach()
        for change in [
            dict(freedive_gpu=field(18, 0, 10)),
            dict(freedive_gpu=field(17, 0)),
            dict(freedive_gpu=field(17, 0, 11)),
            dict(freedive_gpu=field(17, 0, 10, dtype="float32")),
            dict(llm_grid=field(2, 3, cpu=False)),
            dict(llm_grid=field(2)),
            dict(llm_grid=field(-2, -5)),
            dict(llm_grid=None),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.runner.execute_mm_encoder([("image", image(0)[1] | change)])
        with self.assertRaises(ValueError):
            self.runner.execute_mm_encoder([("audio", image(0)[1])])
        self.buffer.read.assert_not_called()
        self.original.assert_not_called()

    def test_wrong_model_dtype_fails_before_opening_a_mapping(self):
        self.runner.dtype = "fp16"
        with self.assertRaisesRegex(TypeError, "BF16"):
            self.worker.freedive_attach("abcd", 409600, 17)
        self.import_buffer.assert_not_called()
