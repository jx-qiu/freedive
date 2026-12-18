"""Run on the vLLM host to check real cross-process BF16 copies without a model."""
import argparse
import multiprocessing
import os

from gateway.cuda_ipc import ExportedBuffer, ImportedBuffer

ROWS, WIDTH = 1024, 5120
OFFSET = 2 * WIDTH
CAPACITY = OFFSET * (ROWS + 1)


def values(device):
    import torch

    rows = torch.arange(ROWS, device=device, dtype=torch.float32).bfloat16()
    return rows[:, None].expand(-1, WIDTH)


def read(device, handle):
    import torch

    torch.cuda.set_device(device)
    with torch.cuda.stream(torch.cuda.Stream()):
        source = ImportedBuffer(handle, CAPACITY)
        try:
            result = source.read(OFFSET, ROWS, WIDTH)
            if not torch.equal(result, values(device)):
                raise ValueError(f"Incorrect BF16 span on GPU {device}")
            print(f"GPU {device} verified {result.nbytes} bytes")
        finally:
            source.close()


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="*", type=int, help="visible worker GPU indices")
    args = parser.parse_args()
    device = int(os.getenv("FREEDIVE_VISION_DEVICE", "0"))
    torch.cuda.set_device(device)
    buffer = ExportedBuffer(device, CAPACITY)
    try:
        buffer.write(OFFSET, values(device).contiguous())
        buffer.fence()
        ctx = multiprocessing.get_context("spawn")
        for worker in args.devices or range(torch.cuda.device_count()):
            process = ctx.Process(target=read, args=(worker, buffer.handle))
            process.start()
            process.join()
            if process.exitcode:
                raise RuntimeError(f"CUDA IPC probe failed on GPU {worker}")
    finally:
        buffer.close()


if __name__ == "__main__":
    main()
