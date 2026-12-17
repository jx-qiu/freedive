# Development and debugging

Use the [Mac prerequisites](../README.md#try-the-demo) and run commands from the repository root. Start with `make check` to exercise the Python agent and the native client without giving the agent control of your desktop.

## Run the local checks

```sh
make check
```

This builds the client, runs both test suites, opens the scripted directory demo and checks simulated inputs on two synthetic displays. Use a logged-in Mac desktop session. The checks use local test servers and work without a model or screen recording permission. The first build may download dependencies.

To narrow a failure, run one part at a time.

| Command | What it checks |
| --- | --- |
| `make test` | Python command parsing, observations, session control, memory, gateway behavior and benchmark graders |
| `make pointer-test` | Swift display mapping, keyboard and pointer events, takeover, image rendering and the instruction panel |
| `make demo` | A scripted model searches a real AppKit test window and checks the result |
| `make setup` followed by `.venv/bin/python -m tests.native_check` | Python and Swift exchange images, queue simulated input and cancel work on synthetic displays |

The Python suite skips the optional [Freefall adapter tests](reports/freefall.md#try-the-comparison-today) unless its upstream source is on `PYTHONPATH`. To rerun just the agent loop and session tests after setup, use the standard library test runner.

```sh
.venv/bin/python -m unittest -v tests.test_loop tests.test_session
```

To exercise a real server without sharing your desktop, use the [color card test](gateway.md#3-test-without-sharing-your-desktop). For a graded task, start with [offscreen WebKit](benchmarks.md#offscreen-webkit).

## Read a run

Preview and live sessions record sensitive data. Review [what gets saved](usage.md#privacy-and-saved-data) before working with these files. For a bug report, give the mode, steps to reproduce, expected result and actual behavior. Keep private images, prompts, credentials and task data out of the report.

1. Find a turn in `.state/metrics.jsonl` by its `task` ID, which the panel or terminal shows as the session ID. Each process gets its own `session` ID. The two IDs match unless you supplied `--task-id`.
2. Follow the turn’s `trace` path relative to `.state/`. Under `runs/<session>/`, numbered files such as `00001-action.json` record requests in order. Plans and summaries also get their own files.
3. Follow `previous` back to the start of that model conversation. The first request contains `system`. Read each update in order, starting with `prefix`, then the image labels and JPEGs, then `prompt`.
4. Compare `output` with `actions` in the metrics. A partial or interrupted reply can contain commands the agent never sent. For a command that did run, check its `native.status` and the **next** observation for the app’s response.

A slot listed in `reused_slots` told the model that its image was unchanged. The corresponding JPEG on disk normally shares storage with the preceding file via a hard link. Recalled images and close-ups appear alongside current displays in the order the model saw them.

## Find the source of a delay

The client appends turn records on pause, completion and exit. Start with these fields in [the agent loop](../agent/loop.py). Times ending in `_ms` are milliseconds.

| Question | Fields to inspect |
| --- | --- |
| Did the agent wait for the screen? | `frame_wait_ms` measures the observation call. `capture.snapshot_ms` covers the native request through receipt of all frames. `displays` gives each frame’s ID, size, estimated age and encoding time. |
| Did it send another image? | Compare `images_sent` and `jpeg_bytes_sent` with `images` and `jpeg_bytes`. Exact image reuse can reduce both upload counts to zero. |
| Did it start a new context? | `context_before` drops to zero in a new window. Compare `context_tokens` with `context_limit`. Input token usage covers the incremental update. |
| How long did the model take? | `ttft_ms` measures time to the first text, including network and queueing. `render_ms` is the gateway’s input rendering time. `stream_span_ms` spans the first and last text updates. |
| When did the Mac act? | `first_action_ms` measures time to the first parsed desktop command. For each action, `native.queue_ms` and `native.execution_ms` separate waiting from execution. `capture.pending` counts outstanding inputs at observation time. |

These intervals can overlap. A high `first_action_ms` may include time spent generating a complete line after the first text arrived. For a closer look, inspect `event_types`, `text_source` and `usage` when available. `planning` and `summaries` track separate calls.

## Interpret an unexpected result

- **No action.** A turn with `status` set to `ok` and an empty `actions` list can be an observation-only reply or a memory operation. Check `rejections` for line numbers and reasons when the model emits invalid commands.
- **Input failed.** Look for `native.status` of `failed` and its error code. The next observation tells the model which input failed. Later actions can still run.
- **The agent clicked but nothing changed.** A `sent` entry in SQLite means the agent dispatched the command. `completed` means the native executor finished. The receiving app may still have ignored it. Check focus, pending input and the next image.
- **Other input states.** Preview marks inputs as `simulated`. A pause or cancellation can leave an input `interrupted`. If the client loses track of the outcome, it marks it `unconfirmed`. Inspect the desktop before retrying.

See [the action reference](actions.md) for command syntax and [the architecture guide](architecture.md) for the timing of capture, dispatch and interruption.
