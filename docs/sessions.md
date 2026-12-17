# Persistent vLLM action sessions

Use this backend for a local or forwarded DeepSeek-V4.1-Flash-1214 server running the [gateway](../gateway/skydive_gateway.py). The same port serves both backends. The default client mode remains `responses`.

## Start the client

After `make setup`, use the endpoint and served model name from your existing `local.mk` or export them in the shell.

```sh
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1/responses
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
SKYDIVE_BACKEND=session make live
```

The banner should include `persistent vLLM`. Use `SKYDIVE_BACKEND=responses make live` to switch back. The Python CLI accepts `--backend session --reasoning none`. The client derives the WebSocket route `/v1/skydive` from the loopback URL and passes the same optional bearer token. It uses the Responses API for summaries, optional planning and independent completion checks.

## Prepare a server

The gateway runs in the vLLM Python API process. It uses private vLLM 0.35.0 APIs and the DeepSeek chat template. Recheck the turn delimiters, image offsets and cancellation behavior before changing the model or vLLM version.

1. Copy `gateway/skydive_gateway.py` into a directory on the server. Preserve the existing launcher for rollback.
2. In a copy of the launcher, set `VLLM_USE_RUST_FRONTEND=0` and prepend the module directory to `PYTHONPATH`. For example, if the module is beside the launcher and the launcher runs from that directory, use `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"`.
3. Append `--middleware skydive_gateway.Gateway` to the existing `vllm serve` command. Keep the model, parallelism, context size and all other deployment settings. Use at least two sequence slots to allow concurrent summaries. Keep the service on a trusted private interface and forward its port to loopback.
4. Start the new launcher when the service is idle. Run the following probe on the client with the two variables above exported. To roll back, restart with the original launcher and select `responses`.

```sh
.venv/bin/python -m tests.session_probe
```

The probe sends synthetic color cards. It checks visual continuity, reuse of an unchanged card, concurrent summarization, retention of a note added during compaction and a standalone Responses request. It lowers the watermark for this test only.

## What persists

The native client captures the display continuously during the instruction. After an action batch, the agent takes the latest eligible observation, respecting the native acknowledgment and freshness checks. It never feeds video into an ongoing decode.

- One WebSocket owns one resumable vLLM generation request per context window. The first turn includes the instructions, goal, working memory and current images. Later turns append new events and observation metadata through `StreamingInput`.
- For each current image slot, the client compares the window identity, crop, dimensions and exact JPEG bytes with the previous turn. An unchanged slot becomes a short text marker. A recalled historical image always travels in full. A new window starts with full current images.
- The single `--watermark` defaults to 0.80. For the tested 307,200-token deployment, the summarizer starts at 245,760 tokens of accumulated context, including visual tokens. The default Responses text-budget triggers are separate.
- With two slots, the agent keeps acting while a text-only Responses request summarizes a snapshot. At the next boundary after it finishes, the agent publishes the summary, retains intervening events and reopens the stream. The new window still incurs prefill latency. With one slot, the agent releases its request before summarizing.
- The gateway reserves 4,096 output tokens before admitting an update. If the update cannot fit, it declines it before decoding. The client finishes compaction and observes again. A first observation that cannot fit is an error.
- Completion review, stopping and steering release the engine request. A rejected completion starts a fresh window. A connection failure stops the run so the agent cannot silently replay an action. The gateway expires an idle connection after 120 seconds.

The native stream uses greedy decoding with reasoning disabled. Both backends validate action lines locally. The native stream lacks the optional server-side regex constraint used by the vLLM Responses path.

In `.state/metrics.jsonl`, look for `backend=session`, `context_before`, `context_tokens`, `context_limit`, `images_sent`, `jpeg_bytes_sent` and `render_ms`. Session input usage counts the incremental update. A reset to zero in `context_before` marks a new window.

## Paired WebKit results

The [per-trial CSV](session-results.csv) covers six offscreen tasks, twice per backend on the same server. Each trial allowed 24 turns and 60 seconds. The second pass reversed the backend and task order. Seed 17 applies to the generated cases. Timing includes failures.

| Metric | Responses | Session |
| --- | ---: | ---: |
| Verified successes | 10/12 | 10/12 |
| External goal reached | 12/12 | 12/12 |
| False positives | 0 | 0 |
| Median task duration | 4.94 s | 2.30 s |
| Median duration for successes | 3.97 s | 2.08 s |
| Mean reported input tokens per action turn | 1,671 | 1,022 |
| Median time to first text, all action turns | 214 ms | 203.5 ms |
| Median time to first text, first turn only | 241.5 ms | 361.5 ms |
| JPEGs sent / available | 166/166 | 150/172 |

Both backends reached the correct state on `studio-drag` twice and failed to confirm completion. These four runs account for 48 action turns per backend and heavily influence pooled timing. Session startup was slower. Responses usage includes cached input tokens, while the session reports newly submitted tokens. Neither number measures GPU work. The sample is small, and decoding constraints and action sequences differ. Treat the timing as a comparison of these runs only.

To reproduce one pass, install the [headless benchmark dependencies](benchmarks.md) and run the following from the repository root with the endpoint and model exported.

```sh
PYTHONPATH="$PWD/.build/suite/pw:$PWD" PLAYWRIGHT_BROWSERS_PATH="$PWD/.build/suite/browsers" \
  .venv/bin/python -m tests.headless --backend session --seed 17 --turns 24 --timeout 60 --trace \
  focus filter sort studio-pick studio-drag desk-pin
```

Repeat with `--backend responses`. These trials exercise a model and offscreen WebKit. They do not measure real macOS application latency or behavior near full context capacity.
