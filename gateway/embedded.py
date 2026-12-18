"""Bind the transport-independent desktop agent to a running vLLM API server."""
import asyncio
from contextlib import asynccontextmanager
import logging

from agent.persistent import GatewayError, InferenceModel
from agent.visual import GPU_VISION_MODES
from server.service import serve
from .pool import gpu_pool
from .skydive_gateway import Engine, adapter_for, serve_session
from .visual import encoder_pool, pipeline


def _video_decoder():
    from .video import Decoder
    return Decoder()


def with_agent(lifespan):
    """Accept WebSocket sessions after vLLM is ready and stop all agents before engine shutdown."""
    @asynccontextmanager
    async def run(app):
        async with lifespan(app) as state:
            config = app.state.engine_client.model_config
            adapter = adapter_for(config.hf_config.model_type)
            app.state.freedive_adapter = adapter
            modes = adapter.VISION_MODES  # The adapter lists its default first.
            worker = app.state.vllm_config.parallel_config.worker_extension_cls
            uses_gpu = any(mode in GPU_VISION_MODES for mode in modes)
            if uses_gpu and worker != "gateway.worker.VisionWorker":
                raise ValueError(f"{adapter.MODEL_TYPE} requires --worker-extension-cls gateway.worker.VisionWorker")
            if not uses_gpu and worker == "gateway.worker.VisionWorker":
                raise ValueError(f"{adapter.MODEL_TYPE} does not support {worker}")

            def model(mode):
                if mode not in modes:
                    raise ValueError(f"{adapter.MODEL_TYPE} does not support vision mode {mode!r}")
                return EmbeddedModel(app.state, mode)

            async with (gpu_pool(app.state), encoder_pool(app.state),
                        serve(model, default_vision=modes[0])):
                yield state

    return run


class EmbeddedModel(InferenceModel):
    backend = "embedded"

    def __init__(self, state, mode):
        if mode in GPU_VISION_MODES:
            if state.freedive_pool is None:
                raise ValueError("GPU vision requires --worker-extension-cls gateway.worker.VisionWorker")
            self.video_decoder = _video_decoder
        super().__init__(state.engine_client.model_config.served_model_name)
        self.state = state
        self.vision = pipeline(state, mode)

    async def open(self):
        return _Channel(self.state)


class _Channel:
    """A single long-lived engine request. Both queues pass Python references."""

    def __init__(self, state):
        self.inputs = asyncio.Queue(maxsize=1)
        self.events = asyncio.Queue(maxsize=64)
        self.task = asyncio.create_task(self._run(state))

    async def _run(self, state):
        try:
            await serve_session(Engine(state), self.inputs, self.events.put)
        except Exception as error:
            # Never expose renderer inputs or engine exceptions to the peer.
            logging.warning("Embedded inference ended (%s)", type(error).__name__)
        finally:
            # Wake a blocked reader. If events remain, receive() drains them
            # before detecting completion. Closing a full queue must not block.
            if self.events.empty():
                self.events.put_nowait(None)

    async def check(self):
        if self.task.done():
            raise GatewayError("Embedded inference session ended. Check the model server log.")

    async def send(self, message):
        await self.check()
        self.inputs.put_nowait(message)

    async def receive(self):
        if self.events.empty():
            await self.check()
        event = await self.events.get()
        if event is None:
            await self.check()
        return event

    async def aclose(self):
        if not self.task.cancelling():
            self.task.cancel()
        await asyncio.shield(asyncio.gather(self.task, return_exceptions=True))
