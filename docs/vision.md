# Direct vision from WebSocket to vLLM

The Mac sends H.264 video to the [WebSocket service](../server/service.py) inside the vLLM API process. The model receives images at turn boundaries. A frame arriving during a reply can change the next turn only.

## Choose a mode

Leave `FREEDIVE_VISION` unset to follow the server. The checkpoint determines the default. A client override applies to one session.

| Checkpoint | Mode | When images are encoded |
| --- | --- | --- |
| DeepSeek | `demand` (default) | Encode just the selected images missing from the session cache at each turn boundary. Video decoding and display preparation continue during replies. |
| DeepSeek | `overlap` (opt-in) | Also encode candidate frames while the model generates a reply. This can reduce the next turn's wait but competes with text generation for GPU time. |
| Hy4 Flash | `pixels` | Decode video on the CPU and send selected RGB views to vLLM's native image processor. |

Use `make live FREEDIVE_VISION=overlap` to try speculative vision encoding on DeepSeek. Both DeepSeek modes use NVDEC and the same sequence-parallel vision tower. The setting leaves language-model decoding unchanged.

## Follow one DeepSeek frame

1. Each [WebSocket session](../server/service.py) keeps a decoder per display. The CPU receives compressed H.264 packets and metadata. [NVDEC](../gateway/video.py) produces a CUDA NV12 surface for each complete access unit. The Mac encoder disables frame reordering, so one decoded frame corresponds to one set of timestamps and input receipts.
2. DLPack exposes the surface to PyTorch. A Triton kernel converts the Mac's video-range input to RGB in separate GPU storage before the decoder recycles its surface. The conversion uses BT.601 for the untagged VideoToolbox and test streams. Alternative color matrices, HDR and streams with B-frames are outside this input format.
3. [RemoteScreen](../server/screen.py) keeps the latest arrival and any selected snapshot for each display. A separate CUDA stream per display resizes the model view, makes inspection crops and computes change-detection thumbnails. It can run while an earlier frame is in the vision transformer. The display publishes completed views to other streams. A heartbeat can reuse the prepared view. For fresh captures, exact GPU comparison allows the previous view identity to be reused when the scaled pixels match. The latest native pixels remain available for inspection. Only scalar equality and change measurements return to the CPU.
4. The [agent](../agent/visual.py) selects views, reuses matching embeddings from its 16-entry session cache and submits all distinct misses together. A shared queue schedules images across sessions. Only in `overlap` mode can a session start encoding early, after the first complete reply line. It keeps one pending candidate per display, encodes one speculative image at a time and joins matching work in progress at selection.
5. The [image processor](../gateway/preprocess.py) implements the checkpoint's resize rules, bicubic filtering, padding, normalization and patch layout on CUDA. The [vision tower](../gateway/tower.py) projects the BF16 patches into language-model embeddings. The prompt preserves display order even when encodes finish out of order.
6. The [DeepSeek adapter](../gateway/deepseek.py) applies the chat template and the [gateway](../gateway/visual.py) hands the workers a descriptor for each selected image. Tokenization, scheduling and actions still run on the CPU. With `FREEDIVE_TRACE=1` the diagnostic writer also downloads model views to create JPEGs. Tracing is off by default.

## Server requirements

Follow the [gateway setup](gateway.md#add-the-gateway-to-vllm) for vLLM 0.35.0 with a single Python API frontend and the [agent listener](websocket.md#run-the-agent-server) configured.

The [encoder pool](../gateway/visual.py) uses one [vision process](../gateway/sequence.py) per local vLLM GPU. Each process loads a complete vision tower from the DeepSeek-V4.1-Flash-1214 checkpoint. All ranks create the same private NCCL groups at startup and warm them with a synthetic image. The language workers retain their own tensor-parallel groups. Allow GPU memory for both sets of workers and NCCL. New input sizes can still trigger kernel selection or compilation.

Use the same visible GPU ordering throughout the local deployment. The GPU path requires PyTorch with cuDNN attention and NCCL, `PyNvVideoCodec==3.0.0`, NVDEC, `libnvcuvid.so.1` and H.264 support at every native capture size.

### How each image uses the GPUs

The coordinator takes up to one image per GPU from the shared FIFO at a time. It selects the largest power-of-two group size that fits those images simultaneously. Groups use contiguous GPU IDs and remain fixed until the whole batch finishes. The queue has no batching timer. Late arrivals wait for the current batch, even when one group finishes early. Cancelling a caller drops its pending work or discards its in-flight result. It never interrupts a shared collective.

Each rank projects the entire patch grid before slicing its rows. This preserves the matrix shape that determines BF16 rounding. Each rank keeps the global rotary positions for its own queries, gathers all ranks' keys and values at every layer, and removes any trailing padding before attention. After the final feature gather, the leader merges the grid, projects the features and adds delimiters. Width one uses this same forward pass with the collectives elided.

### GPU transfer between processes

Use `--worker-extension-cls gateway.worker.VisionWorker` for DeepSeek. The API process and all vLLM GPU workers must run on the same host in separate processes with CUDA IPC and peer access to the encoder device. The extension targets the vLLM 0.35.0 GPU encoder runner.

- The [pool](../gateway/pool.py) allocates a dedicated CUDA buffer on `FREEDIVE_VISION_DEVICE` (default `0`). Budget `FREEDIVE_GPU_BUFFER_MIB` (default `1024`) on that GPU in addition to encoder weights, activations and cached predictions. Each [worker](../gateway/worker.py) opens the allocation once at startup.
- Decode, preview caches and the IPC pool live on the same device. The coordinator allocates an additional staging slot per rank on that device. At width 5,120 each slot holds 2,050 BF16 vectors, about 20 MiB. Ranks read the same RGB slot via CUDA IPC. After the final gather, the leader writes the result into that slot. The coordinator copies each result to independent GPU storage before reusing slots. Control pipes carry dimensions and timings. Only selected spans are copied into the pool. Each image adds 40 bytes of int64 fields to the ordinary prompt metadata. On an encoder cache miss each worker copies the span directly to its local GPU on its current CUDA stream. The API process sends no embedding tensors over the CPU queues.
- Each context window retains its offsets for possible replay. Repeated images in that window reuse offsets. After an abort or close, the gateway waits for all workers to complete their reads before recycling space. This synchronization happens once per window that used the pool.
- At width 5,120, a BF16 token takes 10,240 bytes. The default buffer holds about 104,857 visual tokens across active windows. If an observation cannot fit, the agent closes that window, compacts context and resamples. If even a fresh window cannot fit the observation, the session reports the GPU buffer limit. Increase the buffer or reduce simultaneous sessions.

## Verify the path

Run the following synthetic checks from the repository root in the server environment. The preprocessing check needs the checkpoint configuration. The sequence check loads the full vision weights on every visible GPU. Run it with the same device visibility as the server and enough free GPU memory.

```sh
python -m tests.gpu_video_probe
python -m tests.gpu_preprocess_probe /path/to/DeepSeek-V4.1-Flash-1214
python -m tests.gpu_sequence_probe /path/to/DeepSeek-V4.1-Flash-1214
python -m tests.gpu_ipc_probe 0 1
```

The video check compares CPU and GPU decode plus view preparation on a keyframe and 11 predictive frames at two sizes. It checks colors, historical views and close-ups, then compares parallel display views, thumbnails and crops to serial results. The sequence check compares ordered embeddings from concurrent sessions with serial cuDNN results, including uneven patch grids and a batch twice the size of the pool. It measures the cost of switching group widths by timing each batch twice, first after a different width, then at the same width. The preprocessing check compares patches and image spans against the vLLM reference. The IPC check verifies exact BF16 transfers to worker processes on GPUs 0 and 1. Omit the device list to check every visible GPU.

From a [connected Mac](websocket.md), run `make doctor` to check the Mac and server using the native Swift fixture. `make motion` checks a color change after a simulated click. On DeepSeek, `make gpu-probe` checks two synthetic displays from the initial keyframes through a pair of changed P-frames. Both probes follow the selected mode and check for zero speculative work in `demand`. Run `make motion FREEDIVE_VISION=overlap` to verify that encoding the changed frame overlapped the prior reply. These checks depend on the model following the task instructions.

## GPU group switching on Taiji

On 18 December 2026, the sequence probe measured 21 pairs per batch size on eight H20s with DeepSeek-V4.1-Flash-1214. The first batch of each pair used a different group width from the preceding batch. The second repeated the same inputs and width. Times include scheduling, GPU transfers and the full encode, from the start of selection until all embeddings are available. RGB views were already on the decode GPU. The resident language model was idle.

| Images ready | GPUs per image | Repeated width | Changed width | Median paired difference |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 24.80 ms | 25.44 ms | +0.63 ms |
| 2 | 4 | 40.84 ms | 41.21 ms | +0.41 ms |
| 3 | 2 | 68.35 ms | 67.86 ms | −0.49 ms |
| 4 | 2 | 68.45 ms | 68.81 ms | +0.35 ms |
| 8 | 1 | 120.19 ms | 119.67 ms | −0.50 ms |

Each column is a separate median. Small negative differences reflect run-to-run variation. Creating the worker pool, loading weights and warming each width took 19.2 seconds once. New shapes can add tens of milliseconds on first use. Every tested output matched the serial cuDNN BF16 reference exactly, including a 73 × 61 patch grid. To repeat the measurement, append `--repeats 21` to the sequence probe above. These times exclude video decoding, competing sessions, language inference and Mac input.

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
- `vision_mode` reports the session setting. `speculative_bytes` counts RGB bytes processed by completed background encodes. In `demand` mode both `speculative_bytes` and `vision_overlap_ms` should be zero.
- On turns that submit DeepSeek embeddings, `vision_tokens` counts the exact visual tokens in this update. `vision_publish_ms` measures time spent publishing these embeddings to the shared GPU buffer within `render_ms`. See [engine timings](development.md#find-the-source-of-a-delay) for what happens after rendering.
- `capture.gpu_displays` counts displays decoded and prepared on GPU. `capture.prepared_displays` counts display views ready when selected. `capture.prepare_ms` measures the remaining wait for those views.
- `vision_devices` lists the GPU IDs for each submitted embedding as a list of lists in prompt order. Cached images retain their original group. Unchanged slots have no embedding.
- `vision_path` identifies `pixels`, `embed` or `unchanged`. `vision_ready` counts slots already cached when selection began. `vision_wait_ms` includes time waiting for any outstanding or on-demand work.
- `vision_prepare_ms` and `vision_encode_ms` describe the original preparation of the selected images. The first includes queueing and transfer time. The second measures the leader from its GPU read through its completed write. Both sum per-image times and can exceed wall time when groups run concurrently. Reuse can report work from an earlier turn. `vision_overlap_ms` estimates how much of that work took place during the previous text stream using elapsed time, without CUDA profiling.
- `vision_superseded` and `vision_errors` count replaced candidates and failures between selections. Required GPU work that fails stops the turn and reports an error.
