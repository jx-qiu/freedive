# Development and debugging

Use the [Mac prerequisites](../README.md#prerequisites) and run commands from the repository root. Start with `make check` to exercise the Python agent and the native client without giving the agent control of your desktop.

## Where to make changes

| Component | Owns |
| --- | --- |
| [`agent/`](../agent/) | Turn policy, task memory, action parsing, frame selection and the [inference interface](../agent/persistent.py) |
| [`transport/`](../transport/) and [`server/`](../server/) | Mac frontend, WebSocket video and controls, desktop sessions |
| [`gateway/`](../gateway/) | [vLLM lifecycle](../gateway/embedded.py), [DeepSeek](../gateway/deepseek.py) and [Hy4 Flash](../gateway/hy4.py) adapters, vision encoder and engine requests |

The gateway supplies a model factory to the WebSocket service. Each session gets a model and its own visual cache. Each context window opens a `Channel` for ordered requests and events. The [embedded adapter](../gateway/embedded.py) passes object references. [Dependency tests](../tests/test_embedded.py) keep vLLM, PyTorch and gateway imports out of the agent and WebSocket packages.

## Run the local checks

```sh
make check
```

This builds the client, runs the Python and Swift test suites and checks simulated inputs on two synthetic displays. Use a logged-in Mac desktop session. The checks use local test servers and work without a model or screen recording permission. The first build may download dependencies.

To narrow a failure, run one part at a time.

| Command | What it checks |
| --- | --- |
| `make test` | Python command parsing, WebSocket media, observations, session control, memory, gateway behavior and benchmark graders |
| `make pointer-test` | Swift display mapping, keyboard and pointer events, takeover, video encoding and the instruction panel |
| `make setup` followed by `.venv/bin/python -m tests.native_check` | Python decodes H.264 from Swift and checks simulated input ordering and cancellation on synthetic displays |

The Python suite skips the optional [Freefall adapter tests](reports/freefall.md#try-the-comparison-today) unless its upstream source is on `PYTHONPATH`. To rerun just the agent loop and WebSocket tests after setup, use the standard library test runner.

```sh
.venv/bin/python -m unittest -v tests.test_loop tests.test_persistent tests.test_remote_screen tests.test_ws_media tests.test_ws_session tests.test_embedded
```

For a real [WebSocket deployment](websocket.md), run `make doctor` or simply `make`. The [diagnostic command](../transport/doctor.py) checks permissions and verifies a simulated click on the second display. It reports the Mac and server checks separately and exits with a nonzero status if either fails. Use `make motion` to check that the model sees a changed frame after a simulated click. Both use synthetic video. For a graded task, start with [offscreen WebKit](benchmarks.md#offscreen-webkit). The [Mac client](usage.md#command-line) and both benchmark runners use the same embedded agent.

## Read a run

Preview and live sessions record sensitive data. Review [what gets saved](usage.md#privacy-and-saved-data) before working with these files. For a bug report, give the mode, steps to reproduce, expected result and actual behavior. Keep private images, prompts, credentials and task data out of the report.

1. Find the turn in the Mac’s `.state/metrics.jsonl`. Match the task ID using `task`, then use `session` to distinguish separate connections.
2. With `FREEDIVE_TRACE=1`, follow the turn’s `trace` path relative to the server’s `FREEDIVE_STATE_DIR`. Under `runs/<session>/`, numbered files such as `00001-action.json` record requests in order. Plans and summaries also get their own files. Without tracing, use the timing and status fields below.
3. Follow `previous` back to the start of that model conversation. The first request contains `system`. Read each update in order, starting with `prefix`, then the image labels and JPEGs, then `prompt`.
4. Compare `output` with `actions` in the metrics. A partial or interrupted reply can contain commands the agent never sent. For a command that did run, check its `native.status` and the **next** observation for the app’s response.

A slot listed in `reused_slots` told the model that its image was unchanged. The corresponding JPEG on disk normally shares storage with the preceding file via a hard link. The trace writer downloads GPU views to create these lossy previews. Leave tracing disabled to avoid that copy. The agent passes RGB views or prepared model inputs to vLLM in memory. Recalled images and close-ups appear alongside current displays in the order the model saw them.

## Find the source of a delay

The server sends metrics over the WebSocket as input receipts arrive and on pause. Start with these fields from [the agent loop](../agent/loop.py) and [RemoteScreen](../server/screen.py). Times ending in `_ms` are milliseconds.

| Question | Fields to inspect |
| --- | --- |
| Did the agent wait for a frame? | `capture.frame_wait_ms` measures time to select the latest decoded frames, including the first frame from each display at startup or resume. `capture.snapshot_ms` also includes preparation of the server’s display views. |
| Did the frame follow the last input? | `capture.pending` counts outstanding receipts at selection. Even at zero, `capture.aligned` can be false if video lags. Both fields are diagnostic only. In the same `capture.epoch`, check that `capture.through` reached `native.id` and `capture.confirmed` reached `native.finished` on the targeted display. For keyboard input and app launches check every display. |
| Did the agent include another image? | `images_sent` counts included images. When DeepSeek receives embeddings, `vision_tokens` counts their exact visual tokens. `rgb_bytes` includes unchanged views. |
| Was vision work ready in time? | Check `capture.prepared_displays`, `capture.prepare_ms`, `vision_mode`, `vision_path`, `vision_ready` and `vision_wait_ms`. See [vision metrics](vision.md#read-the-metrics). |
| Did it start a new context? | `context_before` drops to zero in a new window. Compare `context_tokens` with `context_limit`. Input token usage covers the incremental update. |
| How much time went into prompt assembly? | `render_ms` measures gateway rendering. It includes `vision_publish_ms`, the time to publish DeepSeek embeddings through the GPU buffer lease. |
| When did vLLM return the first token? | `engine_first_token_ms` runs from gateway submission of this turn to receipt of its first token ID, including an immediate EOS. |
| How much of that time was inside the engine? | When available, `engine_queued_to_token_ms` runs from engine-core queue admission to the first token. It includes scheduling and worker execution, and excludes frontend submission and delivery overhead. |
| When did the agent see text? | `ttft_ms` runs from the agent’s request through vision, rendering and inference to the first text. `stream_span_ms` spans the first and last text updates. An EOS-only turn has no text. |
| When did the Mac act? | `first_action_ms` measures time to the first parsed desktop command. For each action, `native.queue_ms` and `native.execution_ms` separate waiting from execution. |
| How old was the image when input started? | `native.capture_to_input_ms` starts at capture. `native.confirmed_to_input_ms` starts at the latest confirmation of unchanged pixels. Both use the Mac clock. `displays[].age_ms` is a server estimate that excludes network transit. |

These intervals can overlap. A high `first_action_ms` may include time spent generating a complete line after the first text arrived. For a closer look, inspect `event_types`, `text_source` and `usage` when available. `planning` and `summaries` track separate calls.

## Interpret an unexpected result

- **No action.** A turn with `status` set to `ok` and an empty `actions` list can be an observation-only reply or a memory operation. Check `rejections` for line numbers and reasons when the model emits invalid commands.
- **Input failed.** Look for `native.status` of `failed` and its error code. The next observation tells the model which input failed. Later actions can still run.
- **The agent clicked but nothing changed.** A `sent` entry in SQLite means the agent dispatched the command. `completed` means the native executor finished. The receiving app may still have ignored it. Check focus, pending input and the next image.
- **Other input states.** Preview marks inputs as `simulated`. A pause or cancellation can leave an input `interrupted`. If the client loses track of the outcome, it marks it `unconfirmed`. Inspect the desktop before retrying.

See [the action reference](actions.md) for command syntax and [the architecture guide](architecture.md) for the timing of capture, dispatch and interruption.
