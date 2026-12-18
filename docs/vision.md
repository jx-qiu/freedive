# Direct vision from WebSocket to vLLM

The Mac sends H.264 video to the [WebSocket service](../server/service.py) inside the vLLM API process. The model receives images at turn boundaries. A frame arriving during a reply can change the next turn only. Hy4 Flash supports `pixels` only. DeepSeek supports all three modes below.

## Choose a mode

| Command on the Mac | Work done ahead of the next turn |
| --- | --- |
| `make live FREEDIVE_VISION=overlap` | DeepSeek's default uses NVDEC and CUDA from decode through projected embeddings. A shared pool of GPU encoders can work during language generation. |
| `make live FREEDIVE_VISION=prepare` | Decode and prepare image patches on the CPU during language generation. The language workers encode the selected patches. |
| `make live FREEDIVE_VISION=pixels` | Decode and scale on the CPU. vLLM processes selected RGB views on demand. |

All three modes use the same action protocol, image numbering, coordinate mapping and persistent language session. The client can override the server's `FREEDIVE_VISION` setting for a session. These commands control the desktop. Use the [synthetic probes](#verify-the-path) to measure the pipeline without sharing a screen.

## Follow one frame in overlap mode

1. Each [WebSocket session](../server/service.py) keeps a decoder per display. The CPU receives compressed H.264 packets and metadata. [NVDEC](../gateway/video.py) produces a CUDA NV12 surface for each complete access unit. The Mac encoder disables frame reordering, so one decoded frame corresponds to one set of timestamps and input receipts.
2. DLPack exposes the surface to PyTorch. A Triton kernel converts the Mac's video-range input to RGB in separate GPU storage before the decoder recycles its surface. The conversion uses BT.601 for the untagged VideoToolbox and test streams. Alternative color matrices, HDR and streams with B-frames are outside this input format.
3. [RemoteScreen](../server/screen.py) keeps the latest arrival and any selected snapshot for each display. A separate CUDA stream per display resizes the model view, makes inspection crops and computes change-detection thumbnails. It can run while an earlier frame is in the vision transformer. The display publishes completed views to other streams. A heartbeat can reuse the prepared view. For fresh captures, exact GPU comparison allows the previous view identity to be reused when the scaled pixels match. The latest native pixels remain available for inspection. Only scalar equality and change measurements return to the CPU.
4. The [image processor](../gateway/preprocess.py) implements the checkpoint's resize rules, bicubic filtering, padding, normalization and patch layout on CUDA. The [vision tower](../gateway/tower.py) projects the BF16 patches into language-model embeddings.
5. During generation the [agent](../agent/visual.py) queues at most one new candidate per display and caches up to 16 prepared results per session. At selection it reuses matching entries and joins matching work in progress. At most one image per session is encoded speculatively at a time. The first observation and later misses submit all distinct required images together. A shared queue assigns each image to an idle GPU, including across concurrent sessions. The prompt keeps display order even when encodes finish out of order. Each session owns its own cache.
6. The [DeepSeek adapter](../gateway/deepseek.py) applies the chat template and the [gateway](../gateway/visual.py) hands the workers a descriptor for each selected image. Tokenization, scheduling and actions still run on the CPU. With `FREEDIVE_TRACE=1` the diagnostic writer also downloads model views to create JPEGs. Tracing is off by default.

## Server requirements

Follow the [gateway setup](gateway.md#add-the-gateway-to-vllm) for vLLM 0.35.0 with a single Python API frontend and the [agent listener](websocket.md#run-the-agent-server) configured.

The [encoder pool](../gateway/visual.py) loads a complete [DeepSeek-V4.1-Flash-1214 vision tower](../gateway/tower.py) from the local safetensors checkpoint on each local vLLM rank's GPU before the WebSocket listener starts. Eight local ranks give eight concurrent image encodes across all sessions. One image uses one GPU. The language workers keep their existing tensor-parallel group. Allow memory for vision weights and activations on each device. The first observation can still incur NVDEC initialization and kernel compilation.

Each replica uses BF16 and selects PyTorch's cuDNN attention operator directly to avoid modifying global backend settings during concurrent forwards. The replica probe below tests this operator against serial PyTorch attention on the installed runtime. Install `PyNvVideoCodec==3.0.0` in the model environment and expose NVDEC and `libnvcuvid.so.1` to the process. The runtime must support H.264 decoding at each native capture size. The two CPU benchmark modes use PyAV.

### GPU transfer between processes

Use `--worker-extension-cls gateway.worker.VisionWorker` for the default `overlap` mode. The API process and all vLLM GPU workers must run on the same host in separate processes with CUDA IPC and peer access to the encoder device. The extension targets the vLLM 0.35.0 GPU encoder runner. A deployment using only `prepare` or `pixels` can omit the extension.

- The [pool](../gateway/pool.py) allocates a dedicated CUDA buffer on `FREEDIVE_VISION_DEVICE` (default `0`). Budget `FREEDIVE_GPU_BUFFER_MIB` (default `1024`) on that GPU in addition to encoder weights, activations and cached predictions. Each [worker](../gateway/worker.py) opens the allocation once at startup.
- Decode, preview caches and the IPC pool live on the same device. Other replicas use independent CUDA streams for peer copies of RGB inputs and completed projected embeddings back to that device. Only selected spans are copied into the pool. Each image adds 40 bytes of int64 fields to the ordinary prompt metadata. On an encoder cache miss each worker copies the span directly to its local GPU on its current CUDA stream. The API process sends no embedding tensors over the CPU queues.
- Each context window retains its offsets for possible replay. Repeated images in that window reuse offsets. After an abort or close, the gateway waits for all workers to complete their reads before recycling space. This synchronization happens once per window that used the pool.
- At width 5,120, a BF16 token takes 10,240 bytes. The default buffer holds about 104,857 visual tokens across active windows. If an observation cannot fit, the agent closes that window, compacts context and resamples. If even a fresh window cannot fit the observation, the session reports the GPU buffer limit. Increase the buffer or reduce simultaneous sessions.

## Verify the path

Run the following synthetic checks from the repository root in the server environment. The preprocessing check needs the checkpoint configuration. The replica check loads the full vision weights on every visible GPU. Run it with the same device visibility as the server and enough free GPU memory.

```sh
python -m tests.gpu_video_probe
python -m tests.gpu_preprocess_probe /path/to/DeepSeek-V4.1-Flash-1214
python -m tests.gpu_replica_probe /path/to/DeepSeek-V4.1-Flash-1214
python -m tests.gpu_ipc_probe 0 1
```

The video check compares CPU and GPU decode plus view preparation on a keyframe and 11 predictive frames at two sizes. It checks colors, historical views and close-ups, then compares parallel display views, thumbnails and crops to serial results. The replica check compares ordered embeddings from concurrent sessions with serial cuDNN results, including a batch twice the size of the pool. The preprocessing check compares patches and image spans against the vLLM reference. The IPC check verifies exact BF16 transfers to worker processes on GPUs 0 and 1. Omit the device list to check every visible GPU.

From a [connected Mac](websocket.md), run `make doctor` to check the Mac and the server using the native Swift fixture. For a deeper check, `make gpu-probe` verifies GPU inference on two synthetic displays from the initial keyframes through a pair of changed P-frames. Use `make motion` for one screen that changes during a long reply. These commands simulate input. Their end-to-end checks also depend on the model following the task instructions.

## Taiji measurements with WebSocket video

On the eight-H20 DeepSeek server, the [video probe](../tests/gpu_video_probe.py) measured the following warm medians across ten synthetic predictive frames per size, after two warm-ups. This measures decoding, color conversion, preparation of the model view and thumbnail, and view identification. The CPU baseline uses FFmpeg scaling. The GPU path uses a bicubic filter. The numbers exclude network time, model patch preparation and inference.

| Input | CPU | NVDEC and CUDA |
| --- | ---: | ---: |
| 800 × 600 | 3.97 ms | 1.11 ms |
| 2560 × 1600 | 13.10 ms | 4.36 ms |

On the same server, the [preprocessing probe](../tests/gpu_preprocess_probe.py) matched the CPU reference's BF16 patches and image span assembly exactly for eight synthetic sizes. The GPU filter acts on the same RGB input for this check. It does not imply bitwise equivalence between video decoders.

The one-display motion probe over port 80 measured median time to first token of 91 ms on the initial image and 56 ms on the changed image over three warm runs. Before this change the corresponding measurements were 37 ms and 54 ms. These results predate the shared replica pool. At the time, the initial turn ran a single vision tower on demand. The earlier repeated-card test could also benefit from cross-session image cache hits. Treat these figures as a check of this particular workload. Faster frame preparation alone did not reduce first-token latency here.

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

- `gpu_embedding_bytes` counts the selected BF16 payload and `gpu_descriptor_bytes` counts the descriptor and grid fields. Both exclude other prompt data. Cache hits can reduce actual device traffic. `gpu_buffer_full` marks a window that reached its GPU capacity.
- For WebSocket sessions, `backend` is `embedded`. `speculative_bytes` counts RGB bytes processed by completed background work.
- `capture.gpu_displays` counts displays decoded and prepared on GPU. `capture.prepared_displays` counts display views ready when selected. `capture.prepare_ms` measures the remaining wait for those views.
- `vision_devices` lists the GPU that encoded each submitted embedding, in prompt order. Cached images retain their original encoder ID. Unchanged slots have no embedding.
- `vision_path` identifies `pixels`, `patch`, `embed` or `unchanged`. `vision_ready` counts slots already cached when selection began. `vision_wait_ms` includes time waiting for any outstanding or on-demand work.
- `vision_prepare_ms` and `vision_encode_ms` describe the original preparation of the selected images. Both sum per-image times and can exceed wall time when replicas run concurrently. Reuse can report work from an earlier turn. `vision_overlap_ms` estimates how much of that work took place during the previous text stream using elapsed time, without CUDA profiling.
- `vision_superseded` and `vision_errors` count replaced candidates and failures between selections. Required GPU work that fails stops the turn and reports an error.
