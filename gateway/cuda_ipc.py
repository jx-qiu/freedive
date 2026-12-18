"""GPU-only copies between a vision allocation and local vLLM workers.

The producer must synchronize its writing stream before publishing offsets
and keep the allocation alive until all workers have closed their mappings.
"""
import ctypes


class _Buffer:
    def __init__(self, device, capacity):
        import torch
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        if capacity <= 0 or ctypes.c_size_t(capacity).value != capacity:
            raise ValueError("Invalid CUDA buffer capacity")
        self.capacity = capacity
        self._device = device
        self._cuda = torch.cuda
        self._rt = CudaRTLibrary()
        self._memcpy = self._rt.lib.cudaMemcpyAsync
        self._memcpy.restype = ctypes.c_int
        self._memcpy.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._events = {}

    def _address(self, offset, size):
        if self._ptr is None:
            raise RuntimeError("CUDA buffer is closed")
        if offset < 0 or size <= 0 or offset + size > self.capacity:
            raise ValueError("Copy exceeds CUDA buffer bounds")
        return self._ptr.value + offset

    def _copy(self, dst, src, size):
        stream = self._cuda.current_stream()
        key = stream.cuda_stream
        if key not in self._events:
            self._events[key] = self._cuda.Event()
        # cudaMemcpyDeviceToDevice on the local rank's own stream.
        self._rt.CUDART_CHECK(self._memcpy(dst, src, size, 3, key))
        self._events[key].record(stream)

    def write(self, offset: int, tensor):
        """Queue a copy. Synchronize the current stream before publishing it."""
        import torch

        if (not tensor.is_cuda or tensor.device.index != self._device
                or tensor.dtype not in (torch.bfloat16, torch.uint8) or not tensor.is_contiguous()):
            raise ValueError("Expected contiguous RGB bytes or BF16 on the local CUDA device")
        dst = self._address(offset, tensor.nbytes)
        with self._cuda.device(self._device):
            self._copy(dst, tensor.data_ptr(), tensor.nbytes)
            tensor.record_stream(self._cuda.current_stream())

    def read_rgb(self, offset, height, width):
        import torch
        return self._read(offset, (height, width, 3), torch.uint8, height * width * 3)

    def read(self, offset: int, rows: int, width: int):
        """Queue a copy into worker-local BF16 storage on the current stream."""
        import torch

        if rows <= 0 or width <= 0 or offset % (width * 2):
            raise ValueError("Invalid embedding dimensions or offset")
        return self._read(offset, (rows, width), torch.bfloat16, rows * width * 2)

    def _read(self, offset, shape, dtype, size):
        import torch

        src = self._address(offset, size)
        with self._cuda.device(self._device):
            result = torch.empty(shape, dtype=dtype, device=self._device)
            self._copy(result.data_ptr(), src, size)
            return result

    def fence(self):
        """Wait for the last copy on each stream before reusing the storage."""
        for event in self._events.values():
            event.synchronize()
        self._events.clear()

    def close(self):
        if self._ptr is not None:
            with self._cuda.device(self._device):
                self.fence()
                self._release(self._ptr)
                self._ptr = None


class ExportedBuffer(_Buffer):
    """A dedicated cudaMalloc allocation owned by the vision process."""

    def __init__(self, device: int, capacity: int):
        super().__init__(device, capacity)
        self._release = self._rt.cudaFree
        with self._cuda.device(device):
            self._ptr = self._rt.cudaMalloc(capacity)
            try:
                self.handle = bytes(self._rt.cudaIpcGetMemHandle(self._ptr))
            except BaseException:
                self.close()
                raise


class ImportedBuffer(_Buffer):
    """Map the producer allocation directly into the current worker GPU."""

    def __init__(self, handle: bytes, capacity: int):
        import torch
        from vllm.distributed.device_communicators.cuda_wrapper import cudaIpcMemHandle_t

        super().__init__(torch.cuda.current_device(), capacity)
        if len(handle) != ctypes.sizeof(cudaIpcMemHandle_t):
            raise ValueError("Invalid CUDA IPC handle length")
        self._release = self._rt.cudaIpcCloseMemHandle
        self._ptr = self._rt.cudaIpcOpenMemHandle(cudaIpcMemHandle_t.from_buffer_copy(handle))
