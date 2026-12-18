"""Host checks for vision rank assignment, transfer ownership and shutdown."""
from multiprocessing import Pipe
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from gateway.sequence import Encoder, _receive, group_width


class SequenceTests(unittest.TestCase):
    def test_width_is_largest_aligned_group_fitting_ready_images(self):
        self.assertEqual([group_width(8, n) for n in range(1, 9)], [8, 4, 2, 2, 1, 1, 1, 1])
        for count in range(1, 17):
            for n in range(1, count + 1):
                width = group_width(count, n)
                self.assertEqual(width & (width - 1), 0)
                self.assertLessEqual(n * width, count)
                self.assertGreater(n * width * 2, count)

    def test_receive_preserves_rank_order_and_detects_a_missing_peer(self):
        with_pipe = [Pipe() for _ in range(3)]
        for parent, child in with_pipe:
            self.addCleanup(parent.close)
            self.addCleanup(child.close)
        parents, children = zip(*with_pipe)
        for rank in (2, 0, 1):
            children[rank].send(rank)
        self.assertEqual(_receive(parents, 1), [0, 1, 2])
        children[2].close()
        with self.assertRaises(EOFError):
            _receive(parents, 1)

    def test_group_changes_reuse_slots_only_after_transfers_finish(self):
        encoder = Encoder.__new__(Encoder)
        encoder.hidden = 16
        encoder.stride = 1024
        encoder.buffer = Mock()
        encoder.pipes = []
        workers = []
        for _ in range(8):
            parent, child = Pipe()
            self.addCleanup(parent.close)
            self.addCleanup(child.close)
            encoder.pipes.append(parent)
            workers.append(child)
        for count in (3, 1, 8, 2):
            width = group_width(8, count)
            images = [SimpleNamespace(nbytes=60, ndim=3, shape=(i + 1, 4, 3),
                                      element_size=lambda: 1, contiguous=Mock()) for i in range(count)]
            encoder.buffer.reset_mock()
            encoder.buffer.read.side_effect = list(range(count))
            for rank in range(count * width):
                workers[rank].send((1, 2, 10) if rank % width == 0 else None)
            outputs = encoder._run(images)
            for rank, worker in enumerate(workers):
                if rank >= count * width:
                    self.assertFalse(worker.poll())
                else:
                    self.assertEqual(worker.recv(), (width, rank // width + 1, 4))
            for i, (value, ms) in enumerate(outputs):
                self.assertEqual(value.span, i)
                self.assertEqual(value.devices, tuple(range(i * width, (i + 1) * width)))
                self.assertEqual(ms, 10)
            self.assertEqual([name for name, *_ in encoder.buffer.method_calls],
                             ["write"] * count + ["fence"] + ["read"] * count + ["fence"])
            self.assertEqual([args[0] for args, _ in encoder.buffer.read.call_args_list],
                             [i * encoder.stride for i in range(count)])
