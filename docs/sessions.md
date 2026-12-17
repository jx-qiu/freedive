# Persistent vLLM action sessions

Skydive requires a local or forwarded vLLM server running the [gateway](../gateway/skydive_gateway.py). The tested model is DeepSeek-V4.1-Flash-1214.

## Start the client

After `make setup`, use the endpoint and served model name from your existing `local.mk` or export them in the shell.

```sh
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
make live
```

The banner shows `persistent vLLM`. Live mode, preview, and the benchmark runners all connect to `/v1/skydive`. The client sends the optional bearer token on each connection. Planning and summarization each open a fresh text context on the same gateway and close it when the call finishes.

Use the gateway from this revision for multi-display sessions. Older gateways cap a request at three images. The serving engine needs room for one image per active display plus up to two extra images for detail and recall. Update the middleware and restart the server when it is idle if it still enforces the old cap.

## Prepare a server

The gateway runs in the vLLM Python API process. It uses private vLLM 0.35.0 APIs and the DeepSeek chat template. Recheck the turn delimiters, image offsets and cancellation behavior before changing the model or vLLM version.

1. Copy `gateway/skydive_gateway.py` into a directory on the server. Preserve the existing launcher for rollback.
2. In a copy of the launcher, set `VLLM_USE_RUST_FRONTEND=0` and prepend the module directory to `PYTHONPATH`. For example, if the module is beside the launcher and the launcher runs from that directory, use `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"`.
3. Append `--middleware skydive_gateway.Gateway` to the existing `vllm serve` command. Keep the model, parallelism, context size and all other deployment settings. Use at least two sequence slots to allow concurrent summaries. Keep the service on a trusted private interface and forward its port to loopback.
4. Start the new launcher when the service is idle. Run the following probe on the client with the two variables above exported. Restoring the original launcher removes the gateway and prevents this client from connecting.

```sh
.venv/bin/python -m tests.session_probe
```

The probe sends synthetic color cards. It checks visual continuity, reuse of an unchanged card, concurrent summarization and retention of a note added during compaction. It lowers the watermark for this test only.

## What persists

The native client captures each active display continuously during the instruction. Each completed generation can start another observation while the native queue is executing earlier commands. The agent reports the measured pointer position when available. The pointer sample may be newer than the image. Queued destinations stay internal to gesture execution. Earlier inputs may still be pending or invisible in the images. It never feeds video into an ongoing decode.

- One WebSocket owns one resumable vLLM generation request per context window. The first turn includes the instructions, goal, working memory, current images and display sizes. Later turns append new observations and events through `StreamingInput`. Only changes in display count or image dimensions require a new size list.
- The gateway numbers each image. An ordinary action prompt after the images contains the cursor measurement and the short `Commands only.` cue. An absent `held` or `pending` line means no held inputs or no outstanding commands, respectively. Each failure adds an `input_failed ACTION ERROR` line to the next observation.
- For each current image slot, the client compares the display identity, crop, dimensions and exact JPEG bytes with the previous turn. An unchanged slot becomes a short text marker. A recalled historical image always travels in full. A new window starts with full current images.
- The single `--watermark` defaults to 0.80. For the tested 307,200-token deployment, the summarizer starts at 245,760 tokens of accumulated context, including visual tokens. The text memory budget limits the history included when rebuilding a window.
- With two slots, the agent keeps acting while a separate text-only stream summarizes a snapshot. At the next boundary after it finishes, the agent publishes the summary, retains intervening events and reopens the stream. The new window still incurs prefill latency. With one slot, the agent releases its request before summarizing.
- The gateway reserves 4,096 output tokens before admitting an update. If the update cannot fit, it declines it before decoding. The client finishes compaction and observes again. A first observation that cannot fit is an error.
- Physical takeover, `/stop`, a model request for assistance and desktop lock all pause capture, command dispatch and the active instruction deadline in interactive sessions. The same desktop process, agent, visual history, WebSocket and vLLM request survive the pause. The reader drains any ongoing generation and discards the remaining commands. Resume waits for this boundary, checks the connection and appends an interruption notice, recent dispatch records and fresh images, even when the images are identical. Unlocking resumes work automatically only if there is no manual pause.
- The gateway waits up to 24 hours between requests by default. Set `SKYDIVE_GATEWAY_IDLE_SECONDS` to a positive number of seconds in the vLLM server environment. Install the updated gateway and restart the server to apply the change. Idle contexts can retain GPU cache and a sequence slot. The idle timeout is separate from the active response timeout.
- **Send** appends the new goal and fresh images to the same action stream. This works during a pause and after a completed instruction. Turn and request numbers continue throughout the process. A new goal gets a fresh allowance of turns and active time. **Resume** keeps the remaining allowance for the paused goal.
- A standalone `done RESULT` finishes the instruction on the action stream. The session stays open for follow-ups until you quit. On a single-slot server, requesting an optional plan for a new instruction releases the previous action window and the client rebuilds it from memory.
- If the socket expired or the interrupted generation cannot finish cleanly, the next resume or instruction opens a fresh window using saved text memory and current images. Connection failures during ordinary execution still stop that instruction without replaying actions.

The gateway uses the [DeepSeek-V4.1-Flash-1214 sampling recommendations](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#minimal-inference) of `temperature=1.0` and `top_p=1.0` for actions, plans and summaries. Reasoning stays disabled. All streams use a 4,096-token output limit. Sampling is configured in the server middleware, so restart the gateway after updating it.

The client checks and sends complete action lines as they arrive. It ignores blank lines and standalone periods (`.`) anywhere in the stream. Only successful EOS ends the turn and flushes the final fragment. If no commands remain, the input queue stays untouched. The client appends the latest observation to the same session without waiting for a redraw.

In `.state/metrics.jsonl`, look for `backend=session`, `context_before`, `context_tokens`, `context_limit`, `images_sent`, `jpeg_bytes_sent` and `render_ms`. Session input usage counts the incremental update. A reset to zero in `context_before` marks a new window.

## Historical paired WebKit results

Commit `6b6528e` contains the two backends used for this comparison. At that revision the session client still used HTTP Responses for auxiliary calls. The current client uses WebSockets throughout.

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

To run the same six cases on the current client, install the [headless benchmark dependencies](benchmarks.md) and run the following from the repository root with the endpoint and model exported.

```sh
PYTHONPATH="$PWD/.build/suite/pw:$PWD" PLAYWRIGHT_BROWSERS_PATH="$PWD/.build/suite/browsers" \
  .venv/bin/python -m tests.headless --seed 17 --turns 24 --timeout 60 --trace \
  focus filter sort studio-pick studio-drag desk-pin
```

These trials exercise a model and offscreen WebKit. They do not measure real macOS application latency or behavior near full context capacity.
