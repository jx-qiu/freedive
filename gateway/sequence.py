"""Persistent vision ranks with private NCCL groups and GPU-only image transfers."""
from contextlib import closing
from datetime import timedelta
import logging
from math import isqrt
from multiprocessing import Pipe
from multiprocessing.connection import Connection, wait
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from .cuda_ipc import ExportedBuffer, ImportedBuffer
from .pool import Embedding


def group_width(count, images):
    """Largest power-of-two group that fits every ready image in one wave."""
    return 1 << ((count // images).bit_length() - 1)


def _groups(rank, count, rendezvous):
    import torch
    import torch.distributed as dist

    # A private store keeps the vision ranks out of the language collectives.
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=count,
                            device_id=torch.device("cuda", rank), timeout=timedelta(seconds=90))
    groups = {1: None}
    width = 2
    while width <= count:
        # Even nonmembers create the groups in the same global order.
        for start in range(0, count - width + 1, width):
            ranks = range(start, start + width)
            group = dist.group.WORLD if width == count else dist.new_group(list(ranks))
            if rank in ranks:
                groups[width] = group
        width *= 2
    return groups


def _worker(pipe):
    import torch
    import torch.distributed as dist

    from .tower import Tower

    rank, count, model, rendezvous, handle, stride = pipe.recv()
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    groups = _groups(rank, count, rendezvous)
    try:
        tower = Tower(model, rank)
        with closing(ImportedBuffer(handle, count * stride)) as buffer, torch.inference_mode():
            # Trigger first-use compilation and a real collective at each
            # width before accepting a desktop. Other shapes can still be cold.
            cfg = tower.config
            side = isqrt(cfg.vision_max_n_token) * cfg.vision_downsample_ratio * cfg.vision_patch_size
            sample = torch.zeros((side, side, 3), dtype=torch.uint8, device=tower.device)
            for group in groups.values():
                tower.encode(sample, group)
                torch.cuda.synchronize()
            del sample
            pipe.send(None)
            while True:
                try:
                    command = pipe.recv()
                except EOFError:
                    break
                width, height, pixel_width = command
                offset = (rank // width) * stride
                start = monotonic()
                image = buffer.read_rgb(offset, height, pixel_width)
                result = tower.encode(image, groups[width])
                if result is None:
                    # A different group may use this rank on the very next wave.
                    torch.cuda.current_stream().synchronize()
                    pipe.send(None)
                else:
                    span, rows, cols = result
                    if span.nbytes > stride:
                        raise ValueError("Vision output exceeds its transfer slot")
                    # All peers finished reading this image before the final
                    # feature gather. Reuse the slot for the projected span.
                    buffer.write(offset, span)
                    buffer.fence()
                    pipe.send((rows, cols, (monotonic() - start) * 1000))
                    del span
                del image, result
    finally:
        pipe.close()
        dist.destroy_process_group()


def _receive(pipes, timeout):
    """Observe a broken rank immediately, even if its peers are in a collective."""
    pending = set(pipes)
    results = {}
    deadline = monotonic() + timeout
    while pending:
        ready = wait(pending, timeout=max(0, deadline - monotonic()))
        if not ready:
            raise TimeoutError("Sequence-parallel vision ranks stopped responding")
        for pipe in ready:
            results[pipe] = pipe.recv()
            pending.remove(pipe)
    return [results[p] for p in pipes]


class Encoder:
    """One coordinator thread owns the transfer stream and all rank pipes."""

    def __init__(self, model, count, hub, hidden):
        import torch

        torch.cuda.set_device(hub)
        self.stream = torch.cuda.Stream(device=hub)
        self.hidden = hidden
        # DeepSeek allows 1024 spatial tokens, at most one newline per
        # token and two delimiters. Each slot also fits a full RGB view.
        self.stride = (2 * 1024 + 2) * hidden * 2
        self.buffer = ExportedBuffer(hub, count * self.stride)
        self.pipes = []
        self.workers = []
        # FileStore consults the rendezvous file again at group teardown.
        self.directory = TemporaryDirectory(prefix="freedive-vision-")
        try:
            rendezvous = (Path(self.directory.name) / "nccl").as_uri()
            for rank in range(count):
                parent, child = Pipe()
                self.pipes.append(parent)
                with child:
                    fd = child.fileno()
                    self.workers.append(subprocess.Popen(
                        [sys.executable, "-m", "gateway.sequence", str(fd)], pass_fds=(fd,)))
                parent.send((rank, count, model, rendezvous, self.buffer.handle, self.stride))
            _receive(self.pipes, 300)
        except BaseException:
            self.close(abort=True)
            raise

    def _run(self, images):
        width = group_width(len(self.pipes), len(images))
        active = self.pipes[:len(images) * width]
        for i, image in enumerate(images):
            if (image.nbytes > self.stride or image.ndim != 3
                    or image.shape[-1] != 3 or image.element_size() != 1):
                raise ValueError("Invalid vision RGB transfer")
            self.buffer.write(i * self.stride, image.contiguous())
        self.buffer.fence()
        for rank, pipe in enumerate(active):
            h, w, _ = images[rank // width].shape
            pipe.send((width, h, w))
        replies = _receive(active, 120)
        outputs = []
        for i, (rows, cols, ms) in enumerate(replies[::width]):
            span = self.buffer.read(i * self.stride, rows * (cols + 1) + 2, self.hidden)
            devices = tuple(range(i * width, (i + 1) * width))
            outputs.append((Embedding(span, rows, cols, devices), ms))
        # Cached results own their storage independently of the next wave.
        self.buffer.fence()
        return outputs

    def encode(self, images):
        import torch

        if not self.pipes:
            raise RuntimeError("Sequence-parallel encoder is offline")
        with torch.cuda.stream(self.stream), torch.inference_mode():
            try:
                return self._run(images)
            except (EOFError, OSError):
                # No late reply or partial collective may reach another session.
                self.close(abort=True)
                raise

    def close(self, abort=False):
        if not self.pipes:
            return
        for pipe in self.pipes:
            pipe.close()
        self.pipes.clear()
        deadline = monotonic() + (0 if abort else 15)
        for worker in self.workers:
            try:
                worker.wait(timeout=max(0, deadline - monotonic()))
            except subprocess.TimeoutExpired:
                if not abort:
                    logging.warning("Vision worker %d failed to exit during shutdown", worker.pid)
                worker.kill()
                worker.wait()
        self.directory.cleanup()
        self.buffer.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as connection:
        _worker(connection)
