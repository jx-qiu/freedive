# Development and debugging

Use the [Mac prerequisites](../README.md#try-the-demo) and run commands from the repository root. Start with `make check` to exercise the Python agent and the native client without giving the agent control of your desktop.

## Where to make changes

| Component | Owns |
| --- | --- |
| [`agent/`](../agent/) | Turn policy, task memory, action parsing, frame selection and the [inference interface](../agent/persistent.py) |
| [`rtc/`](../rtc/) and [`server/`](../server/) | Mac frontend, media transport, WebRTC signaling and desktop sessions |
| [`gateway/`](../gateway/) | [vLLM lifecycle and adapter](../gateway/embedded.py), DeepSeek rendering, vision encoder and engine requests |

The gateway supplies a model factory to the WebRTC service. Each session gets a model and its own visual cache. Each context window opens a `Channel` for ordered requests and events. The [embedded adapter](../gateway/embedded.py) passes object references. The [comparison client](../agent/remote.py) implements the same interface over a WebSocket. [Dependency tests](../tests/test_embedded.py) keep vLLM, PyTorch and gateway imports out of the agent and WebRTC packages.

## Run the local checks

```sh
make check
```

This builds the client, runs both test suites, opens the scripted directory demo and checks simulated inputs on two synthetic displays. Use a logged-in Mac desktop session. The checks use local test servers and work without a model or screen recording permission. The first build may download dependencies.

To narrow a failure, run one part at a time.

| Command | What it checks |
| --- | --- |
| `make test` | Python command parsing, WebRTC media, observations, session control, memory, gateway behavior and benchmark graders |
| `make pointer-test` | Swift display mapping, keyboard and pointer events, takeover, video encoding, image rendering and the instruction panel |
| `make demo` | A scripted model searches a real AppKit test window and checks the result |
| `make setup` followed by `.venv/bin/python -m tests.native_check` | Python and Swift exchange images, queue simulated input and cancel work on synthetic displays |

The Python suite skips the optional [Freefall adapter tests](reports/freefall.md#try-the-comparison-today) unless its upstream source is on `PYTHONPATH`. To rerun just the agent loop and WebRTC tests after setup, use the standard library test runner.

```sh
.venv/bin/python -m unittest -v tests.test_loop tests.test_remote_screen tests.test_rtc_media tests.test_rtc_session tests.test_embedded
```

For a real [WebRTC deployment](webrtc.md), run `make rtc-motion` to check that the model sees a changed frame after a simulated click. Use `make rtc-probe` to check a click on the second display and a final report of red then blue. Both use synthetic video. The [gateway probe](gateway.md#3-test-without-sharing-your-desktop) checks the direct JPEG route. For a graded task, start with [offscreen WebKit](benchmarks.md#offscreen-webkit).

For a direct comparison, [configure the gateway on the Mac](gateway.md#configure-the-mac-for-direct-comparisons) and run `.venv/bin/python -m agent`. This runs the loop on the Mac and sends per-turn JPEGs directly to the gateway. It saves screenshots, conversations and task memory locally under `.state/`. The WebRTC client uses `python -m rtc.client`.

## Read a run

Preview and live sessions record sensitive data. Review [what gets saved](usage.md#privacy-and-saved-data) before working with these files. For a bug report, give the mode, steps to reproduce, expected result and actual behavior. Keep private images, prompts, credentials and task data out of the report.

1. Find the turn in the Mac’s `.state/metrics.jsonl`. Match the task ID using `task`, then use `session` to distinguish separate connections.
2. With `FREEDIVE_TRACE=1`, follow the turn’s `trace` path relative to the server’s `FREEDIVE_STATE_DIR`. Under `runs/<session>/`, numbered files such as `00001-action.json` record requests in order. Plans and summaries also get their own files. Without tracing, use the timing and status fields below.
3. Follow `previous` back to the start of that model conversation. The first request contains `system`. Read each update in order, starting with `prefix`, then the image labels and JPEGs, then `prompt`.
4. Compare `output` with `actions` in the metrics. A partial or interrupted reply can contain commands the agent never sent. For a command that did run, check its `native.status` and the **next** observation for the app’s response.

A slot listed in `reused_slots` told the model that its image was unchanged. The corresponding JPEG on disk normally shares storage with the preceding file via a hard link. For WebRTC runs these files are lossy diagnostic previews created by the trace writer. The inference path uses RGB. Recalled images and close-ups appear alongside current displays in the order the model saw them.

## Find the source of a delay

The server sends metrics over the data channel as input receipts arrive and on pause. Start with these fields from [the agent loop](../agent/loop.py) and [RemoteScreen](../server/screen.py). Times ending in `_ms` are milliseconds.

| Question | Fields to inspect |
| --- | --- |
| Did the agent wait for a frame? | `capture.frame_wait_ms` measures the wait for media and input receipts. `capture.snapshot_ms` also includes preparation of the server’s display views. |
| Did the frame follow the last input? | `capture.pending` counts missing receipts. Even at zero, `capture.aligned` can be false if video lags. Compare each display’s `capture.through` with the action’s `native.id` in the same `capture.epoch`. |
| Did the agent include another image? | `images_sent` counts image slots included in the prompt. WebRTC uses in-memory references, so `rgb_bytes_sent` stays zero. `speculative_bytes` counts RGB bytes processed in the background. Local JPEG benchmarks use `jpeg_bytes_sent` and `jpeg_bytes`. |
| Was vision work ready in time? | Check `capture.prepared_displays`, `capture.prepare_ms`, `vision_path`, `vision_ready` and `vision_overlap_ms`. See [vision metrics](vision.md#read-the-metrics). |
| Did it start a new context? | `context_before` drops to zero in a new window. Compare `context_tokens` with `context_limit`. Input token usage covers the incremental update. |
| How long did the model take? | `ttft_ms` measures time from the agent’s request to the first text, including queueing. `render_ms` is the gateway’s input rendering time. `stream_span_ms` spans the first and last text updates. |
| When did the Mac act? | `first_action_ms` measures time to the first parsed desktop command. For each action, `native.queue_ms` and `native.execution_ms` separate waiting from execution. |
| How old was the image when input started? | `native.capture_to_input_ms` starts at capture. `native.confirmed_to_input_ms` starts at the latest confirmation of unchanged pixels. Both use the Mac clock. `displays[].age_ms` is a server estimate that excludes network transit. |

These intervals can overlap. A high `first_action_ms` may include time spent generating a complete line after the first text arrived. For a closer look, inspect `event_types`, `text_source` and `usage` when available. `planning` and `summaries` track separate calls.

## Interpret an unexpected result

- **No action.** A turn with `status` set to `ok` and an empty `actions` list can be an observation-only reply or a memory operation. Check `rejections` for line numbers and reasons when the model emits invalid commands.
- **Input failed.** Look for `native.status` of `failed` and its error code. The next observation tells the model which input failed. Later actions can still run.
- **The agent clicked but nothing changed.** A `sent` entry in SQLite means the agent dispatched the command. `completed` means the native executor finished. The receiving app may still have ignored it. Check focus, pending input and the next image.
- **Other input states.** Preview marks inputs as `simulated`. A pause or cancellation can leave an input `interrupted`. If the client loses track of the outcome, it marks it `unconfirmed`. Inspect the desktop before retrying.

See [the action reference](actions.md) for command syntax and [the architecture guide](architecture.md) for the timing of capture, dispatch and interruption.
