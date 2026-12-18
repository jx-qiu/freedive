"""vLLM worker extension for a single API process's CUDA embedding pool."""


def _metadata(item, name, length):
    import torch

    field = item.get(name)
    if field is None:
        raise ValueError(f"Missing {name} field")
    tensor = field.data
    if not (tensor.is_cpu and tensor.dtype == torch.int64 and tensor.shape == (length,)):
        raise ValueError(f"Expected CPU int64 {name} of length {length}")
    return tensor.tolist()


class _VisionEncoder:
    """Resolve descriptors after vLLM filters cache hits, before it batches inputs."""

    def __init__(self, runner, buffer, pool_id):
        self.original = runner.execute_mm_encoder
        self.width = runner.hidden_size
        self.buffer = buffer
        self.pool_id = pool_id
        self.bytes_read = 0

    def _read(self, modality, item):
        pool_id, offset, tokens = _metadata(item, "freedive_gpu", 3)
        if modality != "image" or pool_id != self.pool_id:
            raise ValueError("Invalid GPU image pool descriptor")
        rows, cols = _metadata(item, "llm_grid", 2)
        # DeepSeek includes a newline for each row and two image delimiters.
        if rows < 1 or cols < 1 or tokens != rows * (cols + 1) + 2:
            raise ValueError("GPU image span does not match its grid")
        embedding = self.buffer.read(offset, tokens, self.width)
        self.bytes_read += embedding.nbytes
        return embedding

    def __call__(self, mm_kwargs):
        # vLLM zips the result with the original ordered list of cache keys.
        outputs = [None] * len(mm_kwargs)
        regular = []
        indices = []
        for i, (modality, item) in enumerate(mm_kwargs):
            if "freedive_gpu" in item:
                outputs[i] = self._read(modality, item)
            else:
                regular.append((modality, item))
                indices.append(i)
        if not indices:
            return outputs
        if len(indices) == len(mm_kwargs):
            return self.original(mm_kwargs)
        for i, output in zip(indices, self.original(regular), strict=True):
            outputs[i] = output
        return outputs


class VisionWorker:
    """Install through --worker-extension-cls and attach after model loading."""

    _freedive_encoder = None

    def freedive_attach(self, handle_hex: str, capacity: int, pool_id: int) -> int:
        import torch

        from .cuda_ipc import ImportedBuffer

        if self._freedive_encoder is not None:
            raise RuntimeError("GPU embedding pool already attached")
        runner = self.model_runner.model_state.encoder_runner
        if runner.dtype != torch.bfloat16:
            raise TypeError("GPU image embeddings require a BF16 model")
        buffer = ImportedBuffer(bytes.fromhex(handle_hex), capacity)
        self._freedive_encoder = _VisionEncoder(runner, buffer, pool_id)
        runner.execute_mm_encoder = self._freedive_encoder
        return self.rank

    def freedive_fence(self) -> int:
        encoder = self._freedive_encoder
        if encoder is None:
            return 0
        encoder.buffer.fence()
        return encoder.bytes_read

    def freedive_detach(self) -> None:
        encoder = self._freedive_encoder
        if encoder is not None:
            encoder.buffer.close()
            self.model_runner.model_state.encoder_runner.execute_mm_encoder = encoder.original
            self._freedive_encoder = None

    destroy_worker_extension = freedive_detach
