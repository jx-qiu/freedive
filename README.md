# Skydive Local

A single visual agent for Apple silicon Macs. It streams action lines from a configurable Responses endpoint, runs them against a native window, and checks the result on a later observation. The included AppKit directory contains three fictional people. Its controls respond to clicks and text through a private pipe, without global mouse or keyboard events.

## Run the demo

Run these commands from this folder in a logged-in Mac desktop session. Setup uses the Swift 6 Command Line Tools, Make, Git, and uv with Python 3.13. The first setup may download Python and dependencies.

```sh
make demo
make live
```

- **`make demo`** uses a scripted loopback Responses server. It exercises inspection, virtual files, rolling compaction, streaming, and AppKit input. It needs no key or macOS privacy grants. The deliberately small `--budget 160` makes window changes visible during the short search.
- **`make live`** uses the configured vision model. This checkout's ignored `local.mk` contains the endpoint and model only. Enter your key at the hidden terminal prompt. Automation can set `SKYDIVE_API_KEY` via a secret manager. Keep keys out of files and command arguments.

Both runs should show `Directory readback · 'Results for Jev'`. This comes from the app's submitted query independently of the model's answer. The planner sees pixels and task text. It has no access to the readback field. Close the demo window or press Control-C to stop.

To use a different provider, set these in your shell. Explicit environment values override the local defaults.

```sh
export SKYDIVE_BASE_URL='https://your-provider.example/v1'
export SKYDIVE_MODEL='your-vision-model'
make live
```

Use either the API root ending in `/v1` or the full `/responses` endpoint. HTTPS is required outside loopback. The provider must accept an inline JPEG, instructions, streamed `response.output_text.delta` and a final `response.completed`. The live adapter uses macOS curl with TLS verification, no redirects or ambient proxies, and a private pipe for the bearer header. Each request uses `store: false`. Provider retention policies may still apply.

For a different directory task, with the environment variables above set, run

```sh
.venv/bin/python -m agent --task 'Search for Design and report who matches.' --hold 5
```

Custom tasks rely on the model's visual verification. `--snapshot PATH` saves the final demo image locally, including on failure. The default limits are 20 turns and 180 seconds after startup. Run `.venv/bin/python -m agent --help` for options.

## How context stays bounded

1. [Capture](agent/desktop.py) runs concurrently at up to about 10 frames per second. An eight-frame ring in [vision.py](agent/vision.py) discards older frames. Each action request gets exactly one current JPEG. Intermediate frames never accumulate in the conversation.
2. The standard view fits within 768 tiles of 32 × 32 pixels. `inspect x y width height` requests one detailed view of that area, up to 2,048 tiles. Coordinates map back through the crop to the source. The tile counts control image dimensions. The provider determines actual token counts.
3. [The loop](agent/loop.py) dispatches up to six complete [command lines](agent/actions.py) per turn as text arrives. A trailing fragment waits for successful stream completion. A changed target, geometry change, or window count change forces replanning. A separate full view must support the final `done` command. A failed stream stops the run. Already acknowledged input is retained and never automatically replayed.
4. [SQLite memory](agent/memory.py) stores the goal, actions, compacted summary, notes and virtual files under a task ID. At 75% estimated occupancy or 64 active events, the same model makes a bounded text-only summary. Each checkpoint retains up to 16 recent events within a quarter of the budget and advances the window index. Failed summaries fall back to bounded text excerpts. The default memory budget estimates 12,000 tokens at three UTF-8 bytes each, excluding instructions, the turn header, image and output.
5. The model can use `note`, `write`, `append`, `read` and `history N [BEFORE_ID]` to recover details. Files live inside SQLite. History pages contain up to 30 events and retrievals are clipped. Reuse `--task-id` with the identical task text to resume memory. This does not restore application state.

The [independent research notes](https://github.com/leezhuuuuu/skydive-research/blob/main/docs/02-architecture/model-and-inference.md) informed the visual budgets and memory design. The ring length, text heuristic, compaction threshold and action grammar are local design choices. [Responses.stream](agent/responses.py) is the inference boundary. This implementation starts a fresh request for each observation and has no access to the provider's KV cache or mid-generation image injection.

## Verified live run

The `hy4-high-tps` model searched the directory using the supplied TokenLink Responses endpoint. It chose a close-up of the heading and then returned to the full image. Only the test window was sent. This short run used the default budget and required no compaction.

| Turn | Image | Input tokens | Elapsed | Observed behavior |
| --- | --- | ---: | ---: | --- |
| 1 | 1100 × 672 | 1,123 | 7.67 s | Focused the field, typed Jev, clicked Search |
| 2 | 1100 × 672 | 1,158 | 5.36 s | Requested a close-up |
| 3 | 394 × 79 | 462 | 5.70 s | Inspected the result heading |
| 4 | 1100 × 672 | 1,173 | 3.87 s | Reported the verified heading |

[Open the saved result](docs/verified-search.jpg). Timings cover each streamed response and any actions performed during it. They describe one run.

## Optional single-app control

`make client` builds the [pinned Freefall client](https://github.com/walidboulanouar/freefall/tree/e369e3ecf6733df6e6de389d2050f487c8f361cf/app) in `.build/freefall` using its [MIT license](docs/FREEFALL-LICENSE.txt). A [small patch](native/freefall.patch) raises the local capture resolution and supports a no-capture dry run for testing. The client connects to Python over a temporary loopback WebSocket.

```sh
make doctor
# With SKYDIVE_BASE_URL and SKYDIVE_MODEL exported, open an empty TextEdit document.
.venv/bin/python -m agent --app TextEdit --task 'Type Hello into the empty document.'
```

**Even a dry run sends the selected app's visible windows to the configured provider.** Close sensitive windows first. The default runs one planning turn and simulates input. Add `--execute` for background actions with terminal approval for each command. Check Screen Recording for capture and Accessibility, event posting and Input Monitoring for execution in macOS Privacy & Security. A native takeover signal or double Escape stops the session when the input tap is available. Control-C also works. Treat screenshots and model suggestions as untrusted. Confirm only intended operations.

## Verification and local data

- `make test` runs the Python suite, including a 100-step compaction and resume test, interruption handling, stale target checks, and HTTP streaming over loopback.
- `make check` also builds the native client, checks synthetic frames and four dry-run acknowledgments, and runs the offline AppKit search. No real desktop pixels or posted input are needed for this check.
- `.state/tasks.sqlite` contains unencrypted task text, including typed strings. `.state/metrics.jsonl` records per-turn image dimensions, timing, window index, and provider token usage when available. Completed summary calls appear under `summaries`. The app saves no image history by default. Local task data grows on disk as tasks accumulate. Both state and build directories are ignored by Git.
