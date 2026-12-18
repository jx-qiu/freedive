# Where the first token spends its time

Measured on 18 December 2026 with DeepSeek-V4.1-Flash-1214, eight H20 GPUs, tensor parallelism 8, expert parallelism, vLLM 0.35.0 and DSpark with up to five draft tokens. DeepSeek vision ran on demand. The server allowed eight sequences and 8,192 batched tokens. All 241 synthetic WebSocket turns reported zero speculative image bytes and zero overlap.

## One client

The [probe](../../tests/ws_prefill.py) streamed H.264 cards to the deployed server and acknowledged commands in memory. Each changed display had a moving marker. The unchanged case used one static card. Medians in milliseconds exclude the first turn of each session. All subsequent turns sent exactly the intended number of images. Each column has its own median.

| Changed displays | Warm turns | Added tokens (visual) | Vision wait | Render | Engine queue to token | Gateway submit to token | First text | First command |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 24 | 24 (0) | 0.0 | 0.4 | 21.7 | 22.6 | 23 | 41 |
| 1 | 24 | 935 (914) | 30.7 | 0.9 | 54.7 | 56.5 | 89 | 106 |
| 2 | 24 | 1,885 (1,859) | 46.6 | 1.0 | 80.9 | 83.2 | 131 | 149 |
| 3 | 45 | 2,852 (2,821) | 72.3 | 1.1 | 113.2 | 115.9 | 189 | 209 |

**How to read these columns.** Vision wait precedes rendering. Rendering includes publishing embeddings into shared GPU storage, which took 0.30–0.35 ms at the median. Gateway submit to token includes the engine interval. The latter includes queueing, worker transfers, prefill and sampling through the first token. On streaming updates, this build of vLLM refreshes the queue and first-token timestamps but retains the original scheduled timestamp. Subtracting that timestamp would overstate prefill. The [per-turn metrics](../development.md#find-the-source-of-a-delay) therefore report the combined engine interval.

First text and first command start when the agent requests inference. They exclude capture, network transit to the server and physical execution. The first command also needs decoding through the end of an action line.

With three displays and the same 2,852 added tokens, median engine time rose from 109.2 ms below 20k retained tokens (6 turns) to 117.4 ms above 100k (11 turns, up to 129,632). Adding a changed display had a larger effect than this increase in retained history.

## Text controls and input shape

On the same idle deployment, separate one-token completions with randomized token IDs took **54.3, 80.1 and 108.2 ms** of vLLM-reported prefill at 935, 1,885 and 2,852 prompt tokens. Each length used ten measured trials in randomized order after warmup. Each trial had exactly one new request in the prefill counter and zero cached tokens. Queue time was about 0.02 ms. These fresh requests differ from persistent image turns in prefix length, content and scheduling. They show that comparable costs occur even without image transfer. They cannot isolate worker GPU copy time.

The time can drop as input grows. Text prefill fell from 59.9 ms at 640 tokens to 46.3 ms at 641 (seven warm trials each). Two pairs of WebSocket sessions in reverse order on the second pass reproduced the effect with image embeddings.

| Synthetic display | Added tokens | Median engine time, first run | Second run |
| --- | ---: | ---: | ---: |
| 1,302 × 798 | 631 | 60.8 ms | 60.5 ms |
| 1,304 × 798 | 650 | 46.5 ms | 46.2 ms |

The server has prefill CUDA graph sizes of 640 and 768 tokens. The discontinuity coincides with that boundary. To distinguish graph padding from kernel selection, profile the same 631-token update with and without the 640 capture size on an isolated replica. Trace the actual selected shape and time spent in attention, expert routing, matrix operations and collectives. Include 935 and 1,885 tokens because these are common full-display shapes. The measurements give no reason to change live screen geometry.

## Four clients

With four sessions each changing two displays, the 52 warm turns had a median 177 ms of vision wait, 323 ms inside the engine, 544 ms to first text and 825 ms to the first command. The median delay from first text to the first command rose from 18 ms alone to 255 ms. Demand mode removes speculative vision, but one client's requested vision work can still run during another's generation.

In a separate text-only control, four simultaneous 1,885-token requests raised mean per-request prefill from 80 to 203 ms. Starting them 50 ms apart gave 109 ms prefill and 26 ms of queueing. These are medians of seven batch means after warmup, each requesting one output token. Staggering also raised the total time to finish all four requests from 277 to 303 ms. A fixed delay trades latency against throughput.

The next scheduling experiment should compare shorter prefill batches with the current 8,192-token budget under mixed prefill and decode. Measure first-command p50 and p95 **and** completed commands per second. Keep the GPU vision workload and DSpark fixed. The text controls alone cannot attribute the entire multi-client slowdown.

## Repeat the WebSocket measurements

Set `FREEDIVE_URL` in your shell as in [benchmark setup](../benchmarks.md#prepare-your-terminal). The probe prints one JSON record per turn. It uses simulated inputs only.

```sh
for n in 0 1 2; do
    .venv/bin/python -m tests.ws_prefill --changing "$n" --turns 25
done
.venv/bin/python -m tests.ws_prefill --changing 3 --turns 46
.venv/bin/python -m tests.ws_prefill --changing 2 --clients 4 --turns 14
for width in 1302 1304 1304 1302; do
    .venv/bin/python -m tests.ws_prefill --changing 1 --size "$width" 798 --turns 16
done
```

Filter to `turn > 1` and `images_sent == changing`. Check `usage.input_tokens`, `vision_mode` and `context_before` before comparing sessions. A run on a busy server or with a different checkpoint can have different scheduling and token counts.
