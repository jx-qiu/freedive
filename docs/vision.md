# Direct vision from WebSocket to vLLM

The Mac sends H.264 video to the [WebSocket service](../server/service.py) inside the vLLM API process. The agent decodes video and prepares the next observation while DeepSeek generates commands. The model receives images at turn boundaries. A frame arriving during a reply can change the next turn only.

## Choose a mode

| Command on the Mac | Work done ahead of the next turn |
| --- | --- |
| `make live` | The default `overlap` mode uses an independent GPU vision encoder to prepare embeddings during language generation. |
| `make live FREEDIVE_VISION=prepare` | Run vLLM's image processor on the CPU during language generation. The language workers encode the selected patches. |
| `make live FREEDIVE_VISION=pixels` | Decode and scale on the server. vLLM processes selected RGB views on demand. |

All three modes use the same action protocol, image numbering, coordinate mapping and persistent language session. The client can override the server's `FREEDIVE_VISION` setting for a session. These commands control the desktop. Use the [synthetic probes](#verify-the-path) to measure the pipeline without sharing a screen.

## Follow one frame

1. [RemoteScreen](../server/screen.py) runs one preparation worker per display. FFmpeg scales YUV to model-sized RGB in a single conversion. An idle confirmation shares the previous result. A busy worker keeps the latest arrival and honors any snapshot that the agent has already selected. Full-resolution RGB conversion waits until a close-up needs it.
2. Each [RGB view](../agent/vision.py) has a digest over its dimensions and pixels. The agent uses it to match each view to prepared results. Unchanged slots keep their usual text labels.
3. During a reply, the agent processes one candidate at a time. Each display has at most one waiting candidate. A newer frame supersedes its predecessor. Each session keeps up to 16 prepared results in memory.
4. At the next turn, the agent selects frames using the display layout and input receipts. When every required image matches a prepared result, the [embedded adapter](../gateway/embedded.py) receives references to the CPU patches or GPU encoder outputs. On a miss, it immediately uses RGB image references for all required views. This avoids mixing input formats in a single vLLM update.
5. The gateway applies the DeepSeek chat template. For CPU patches it relocates each prepared image span to its position in the actual prompt. Background preparation bypasses the normal sender cache because vLLM may never receive that frame. For GPU embeddings it passes an offset, token count, pool identifier and image grid to the workers. Only selected views enter the conversation.

The agent and vLLM renderer share references in the API process. Decoded RGB and image preprocessing still use host memory. The selected BF16 embeddings stay on the GPUs. Optional server traces produce JPEG previews separately. Both [freedive benchmark runners](benchmarks.md) use this same video and inference path.

## Server requirements

Follow the [gateway setup](gateway.md#add-the-gateway-to-vllm) for vLLM 0.35.0 with a single Python API frontend and the [agent listener](websocket.md#run-the-agent-server) configured.

The [GPU encoder](../gateway/tower.py) targets DeepSeek-V4.1-Flash-1214 on NVIDIA GPUs. It reads vision and projection weights from the local safetensors checkpoint on first use. It uses BF16, cuDNN attention and a single worker independent of the language workers' tensor-parallel group. The first GPU call can miss while the encoder loads.

### GPU transfer between processes

Use `--worker-extension-cls gateway.worker.VisionWorker` for the default `overlap` mode. The API process and all vLLM GPU workers must run on the same host in separate processes with CUDA IPC and peer access to the encoder device. The extension targets the vLLM 0.35.0 GPU encoder runner. A deployment using only `prepare` or `pixels` can omit the extension.

- The [pool](../gateway/pool.py) allocates a dedicated CUDA buffer on `FREEDIVE_VISION_DEVICE` (default `0`). Budget `FREEDIVE_GPU_BUFFER_MIB` (default `1024`) on that GPU in addition to encoder weights, activations and cached predictions. Each [worker](../gateway/worker.py) opens the allocation once at startup.
- Only selected spans are copied into the pool. Each image adds 40 bytes of int64 fields to the ordinary prompt metadata. On an encoder cache miss each worker copies the span directly to its local GPU on its current CUDA stream. The API process sends no embedding tensors over the CPU queues.
- Each context window retains its offsets for possible replay. Repeated images in that window reuse offsets. After an abort or close, the gateway waits for all workers to complete their reads before recycling space. This synchronization happens once per window that used the pool.
- At width 5,120, a BF16 token takes 10,240 bytes. The default buffer holds about 104,857 visual tokens across active windows. If the complete observation cannot fit, all views in that turn use the existing RGB path.

## Verify the path

On the model host, run `python -m tests.gpu_ipc_probe 0 1` in the vLLM environment to check exact BF16 transfers to separate processes on GPUs 0 and 1. Omit the device list to check every visible GPU. This uses synthetic data and requires no model weights.
Run `make motion` from a [connected Mac](websocket.md). The probe changes a synthetic H.264 card after a simulated click and asks for a long note in the same reply, giving vision work time to overlap. It checks the new color, input sequence, embedded execution and selected vision path. The two background modes also require positive overlap.

On the first run after a restart, the GPU encoder can still be loading when the card changes. A correct color answer with only `pixels` means the agent used the fresh RGB fallback. Repeat the probe to check warm GPU overlap. If the server uses a different default, specify the expected mode on the Mac.

```sh
make motion
make motion FREEDIVE_VISION=prepare
make probe
```

## Historical Taiji results

**These timings describe the earlier two-process deployment.** Its agent sent RGB over loopback to the vLLM gateway. The [comparison probe at revision `d2a80f8`](https://github.com/jx-qiu/freedive/blob/d2a80f8cc6f9efddcc4b074961799f87cc445524/tests/vision_probe.py) measured DeepSeek-V4.1-Flash-1214 on eight H20 GPUs with the extra encoder sharing GPU 0.

The probe rotated the mode order, discarded one warm-up per mode and measured five trials per mode. Within each round all four modes saw the same new 1536 × 960 text card. The model counted to 140 on the preceding turn, then identified the card's background color. All measured replies identified the correct color and used 896 input tokens for that update. [Raw trials and medians](https://github.com/jx-qiu/freedive/blob/d2a80f8cc6f9efddcc4b074961799f87cc445524/docs/reports/vision.jsonl) include the warm-up as round zero.

| Mode | Prior text stream | Next reply | Combined | Gateway rendering | Confirmed overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| JPEG baseline | 552 ms | 152.08 ms | 704.08 ms | 36.75 ms | 0 ms |
| Direct RGB | 553 ms | 149.06 ms | 701.06 ms | 30.83 ms | 0 ms |
| CPU preparation | 552 ms | 107.40 ms | **659.73 ms** | 0.55 ms | 34.97 ms |
| GPU encoding | 684 ms | **77.72 ms** | 761.73 ms | 1.59 ms | 276.23 ms |

The prior stream spans the first and last text deltas. The next reply spans the turn boundary through the complete color answer, including any remaining image preparation. Combined time is the median of the two intervals summed per trial. The test excludes the prior prefill, network transport, display capture and native execution. Short replies and constantly changing video offer fewer opportunities for reuse. These timings describe the synthetic workload.

In a separate server test, preparing one decoded 2560 × 1600 H.264 frame as a 1568 × 980 view took a median **9.76 ms**, down from **77.61 ms** with the previous full-resolution conversion, resize and JPEG path. Both measurements used the same frame, two warm-ups and 25 fresh conversions. This excludes decoding and inference.

## Read the metrics

- `gpu_embedding_bytes` counts the selected BF16 payload and `gpu_descriptor_bytes` counts the descriptor and grid fields. Both exclude other prompt data. Cache hits can reduce actual device traffic. `gpu_buffer_full` records a capacity fallback.
- For WebSocket sessions, `backend` is `embedded`. `speculative_bytes` counts RGB bytes processed by completed background work.
- `capture.prepared_displays` counts display views ready when selected. `capture.prepare_ms` measures the remaining wait for those views.
- `vision_path` identifies `pixels`, `patch`, `embed` or `unchanged`. `vision_ready` counts slots served by background preparation. `vision_wait_ms` measures foreground image selection.
- `vision_prepare_ms` and `vision_encode_ms` describe the original preparation of the selected images. Reuse can report work from an earlier turn. `vision_overlap_ms` estimates how much of that work took place during the previous text stream using elapsed time, without CUDA profiling.
- `vision_superseded` and `vision_errors` count replaced candidates and failures between selections. Repeated misses use direct RGB. Check the gateway log if errors persist.
