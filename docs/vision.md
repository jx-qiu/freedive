# Direct vision from WebRTC to vLLM

The Mac sends H.264 video. The agent server decodes it and prepares the next observation while DeepSeek generates commands. The model still receives images at turn boundaries. A frame arriving during a reply can change the next turn only.

## Choose a mode

| Command on the Mac | Work done ahead of the next turn |
| --- | --- |
| `make live FREEDIVE_VISION=pixels` | Decode and scale on the server. vLLM processes selected RGB views on demand. |
| `make live` | The default `prepare` mode also runs vLLM's image processor on CPU. The language workers encode the selected patches. |
| `make live FREEDIVE_VISION=overlap` | An independent GPU vision encoder prepares embeddings during language generation. |

All three modes use the same action protocol, image numbering, coordinate mapping and persistent language session. The client can override the server's `--vision` setting for a session. These commands control the desktop. Use the [synthetic probes](#verify-the-path) to measure the pipeline without sharing a screen.

**Use `prepare` on a fully occupied machine.** On our eight-GPU host it had the lowest combined time. GPU encoding reduced the wait after a turn but competed with decoding on GPU 0. Test `overlap` if that wait matters most, or if you have a spare GPU.

## Follow one frame

1. [RemoteScreen](../server/screen.py) runs one preparation worker per display. FFmpeg scales YUV to model-sized RGB in a single conversion. An idle confirmation shares the previous result. A busy worker keeps the latest arrival and honors any snapshot that the agent has already selected. Full-resolution RGB conversion waits until a close-up needs it.
2. Each [RGB view](../agent/vision.py) has a SHA-256 digest over its dimensions and pixels. [The agent](../agent/visual.py) sends an eight-byte width and height header followed by packed RGB on a binary WebSocket to `/v1/skydive/vision` on loopback. The [gateway](../gateway/visual.py) checks the dimensions and recomputes the digest. The prompt references the connection owner and image digests. Unchanged slots keep their usual text labels.
3. During a reply, a separate connection processes one candidate at a time. Each display has at most one waiting candidate. A newer frame supersedes its predecessor. Both the background and on-demand connections retain at most 16 images each. Closing a connection drops its gateway references.
4. At the next turn, the agent selects frames using the usual display layout and input receipts. Every required image must be ready and match exactly. On a miss, the agent immediately uses the independent RGB connection for all required views. This avoids mixing patches or embeddings with raw images in a single vLLM update. Prepared references remain protected until the first token confirms the prompt was consumed.
5. The gateway applies the DeepSeek chat template. For CPU patches it relocates each prepared image span to its position in the actual prompt. Background preparation bypasses the normal sender cache because vLLM may never receive that frame. For GPU embeddings it passes the projected image tokens and grid to vLLM. Only selected views enter the conversation.

This path removes JPEG encoding, base64 and JPEG decoding from WebRTC inference. It still copies RGB over loopback and transfers tensors between host and device. Optional server traces produce JPEG previews separately. The local comparison harness still accepts JPEG inputs.

## Server requirements

Follow the [gateway setup](gateway.md#add-the-gateway-to-vllm) for the Python frontend of vLLM 0.35.0. Keep the gateway and agent together on a trusted host. The image cache is local to one API process.

The [GPU encoder](../gateway/tower.py) targets DeepSeek-V4.1-Flash-1214 on NVIDIA GPUs. It reads vision and projection weights from the local safetensors checkpoint on first use. It uses BF16, cuDNN attention and a single worker independent of the language workers' tensor-parallel group. The gateway returns CPU tensors to the vLLM input path. Enable `--enable-mm-embeds` and allow additional GPU memory for weights and activations. To select a different visible CUDA device, set `FREEDIVE_VISION_DEVICE` before launching vLLM. The default is `0`. The first GPU call can miss while the encoder loads.

## Verify the path

Run these from a [connected Mac](webrtc.md). The first command uses the native encoder and two simulated displays. The motion probe uses generated H.264 video. It changes a card after a simulated click and asks for a long note in the same reply, giving vision work time to overlap. It checks the new color, input sequence, selected path, positive overlap and zero JPEG traffic.

```sh
make rtc-probe
make rtc-motion FREEDIVE_VISION=prepare
make rtc-motion FREEDIVE_VISION=overlap
```

Run the [comparison probe](../tests/vision_probe.py) in the agent environment on the model host with an otherwise idle gateway.

```sh
python -m tests.vision_probe --rounds 5
```

### Taiji results

We measured DeepSeek-V4.1-Flash-1214 on eight H20 GPUs with the extra encoder sharing GPU 0. The probe rotates the mode order, discards one warm-up per mode and measures five trials per mode. Within each round all four modes see the same new 1536 × 960 text card. The model counts to 140 on the preceding turn, then identifies the card's background color. All measured replies identified the correct color and used 896 input tokens for that update. [Raw trials and medians](reports/vision.jsonl) include the warm-up as round zero.

| Mode | Prior text stream | Next reply | Combined | Gateway rendering | Confirmed overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| JPEG baseline | 552 ms | 152.08 ms | 704.08 ms | 36.75 ms | 0 ms |
| Direct RGB | 553 ms | 149.06 ms | 701.06 ms | 30.83 ms | 0 ms |
| CPU preparation | 552 ms | 107.40 ms | **659.73 ms** | 0.55 ms | 34.97 ms |
| GPU encoding | 684 ms | **77.72 ms** | 761.73 ms | 1.59 ms | 276.23 ms |

The prior stream spans the first and last text deltas. The next reply spans the turn boundary through the complete color answer, including any remaining image preparation. Combined time is the median of the two intervals summed per trial. The test excludes the prior prefill, WebRTC transport, display capture and native execution. Short replies and constantly changing video offer fewer opportunities for reuse. These timings describe the synthetic workload.

In a separate server test, preparing one decoded 2560 × 1600 H.264 frame as a 1568 × 980 view took a median **9.76 ms**, down from **77.61 ms** with the previous full-resolution conversion, resize and JPEG path. Both measurements used the same frame, two warm-ups and 25 fresh conversions. This excludes decoding and inference.

## Read the metrics

- `capture.prepared_displays` counts display views ready when selected. `capture.prepare_ms` measures the remaining wait for those views.
- `vision_path` identifies `pixels`, `patch`, `embed` or `unchanged`. `vision_ready` counts slots served by background preparation. `vision_wait_ms` measures foreground image selection and transfer.
- `vision_prepare_ms` and `vision_encode_ms` describe the original preparation of the selected images. Reuse can report work from an earlier turn. `vision_overlap_ms` is a conservative estimate of matched preparation within the previous observed text stream. It uses elapsed time around the upload and receipt, without CUDA profiling.
- `rgb_bytes_sent` counts foreground pixel bytes. `speculative_bytes`, `vision_superseded` and `vision_errors` track completed background uploads, replaced candidates and failures between selections. Repeated misses use direct RGB. Check the gateway log if errors persist.
