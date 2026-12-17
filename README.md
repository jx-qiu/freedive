# Skydive Local

A single visual agent for Apple silicon Macs. Describe a task in the terminal and the model chooses which applications to open, where to click, and what to type. You can change the instruction during a run or follow up after it finishes.

## Try the second pointer

Run `make cursor-demo` and move your mouse. The agent's colored pointer visits four positions on the main display independently. The demo uses generated gray frames and simulated movement. It needs no API key, takes no screenshots and posts no clicks.

In `make live`, the colored pointer shows where the agent is acting. The native client sends actions through macOS Accessibility or to the process owning the window at that point. Your mouse stays under your control. To work side by side, leave the agent's window visible and use a different app. The agent's typing goes to the app it last clicked or opened, even if you switch to another app. Scrolling and hovering do not redirect its typing.

Both of you still share a desktop, clipboard and the state of each app. Editing the same field can interfere with the task. Opening an app in the background can leave it covered. The agent can target that window directly with keys, clicks and scrolling. Desktop clicks go to the window on top at the selected point. Some apps ignore background events.

For unattended tasks, `SKYDIVE_FOREGROUND=1 make live` lets the client bring the keyboard window's app forward for direct key and mouse button events. Some apps ignore shortcuts or gestures while inactive. **This can redirect your physical typing.** Use the overlay Stop button or double Escape with Input Monitoring before typing again. Leave the option unset for parallel work. Both modes use the separate pointer. An app that takes exclusive pointer control can temporarily hide your Mac's cursor.

The [operator prompt](agent/actions.py) tells the model to handle routine decisions, setup, recovery and verification itself. It can switch apps or use a different approach within your instructions. It should finish independent work before asking for help. The prompt requires clear user authorization for sending messages, purchases and deleting user data. These are instructions to the model. Live mode has no separate confirmation dialog for each action.

## Start a session

Run these commands from the project folder in a logged-in macOS desktop session. Setup uses Swift 6 Command Line Tools, Git, Make, and uv with Python 3.13. The first build downloads the pinned native client and Python dependencies.

Export `SKYDIVE_API_KEY` only if your endpoint requires authentication. If your key already has another variable name, [select it once](#configuration) in `local.mk`. Live and preview sessions never prompt for a key.

```sh
make doctor
make live
```

1. Check the output of `make doctor`. Enable Screen Recording and Accessibility for your terminal or the client listed by macOS in System Settings → Privacy & Security. Confirm that Screen Recording and Post events pass. Enable Input Monitoring for the global double-Escape stop shortcut. Reopen the terminal if macOS asks.
2. Run `make live`. The ignored `local.mk` on this Mac supplies the endpoint and model. The terminal shows the destination host and waits for your instruction.
3. Move the pointer onto the display you want to use. Enter an instruction and press Return. That display stays in image 1 for the entire instruction. Image 2 can show a window on another display. The agent can act independently on either image.
4. To steer the agent, return to the terminal, type the correction and press Return. The agent also waits for follow-ups after finishing. Each instruction gets a fresh set of screen observations and keeps the session's memory.

**Both `make live` and `make preview` send full-display images, app names, visibility and task text to the configured provider.** When the agent has a keyboard target, the provider can also receive an image of its window, even if it is covered or on another display. A recalled view can resend an earlier image from this instruction. Close sensitive windows and hide notifications before starting. `make live` executes background actions without asking on each action. `make preview` simulates the first nonblank action batch for each instruction. `make demo` runs a separate, local AppKit test with a scripted server and no desktop capture.

### Example conversation

Enter each instruction as a separate line. You can interrupt the current task with the next line.

```text
Open Calculator, calculate 27 times 43, then put the result in a new TextEdit document.
Include the original expression on the same line.
把上一行改成中文说明，先不要保存。
```

| Input | Behavior |
| --- | --- |
| New instruction | Cancels the active response and starts from a new full-screen observation. Earlier instructions remain in history. |
| Ordinary mouse movement, clicks, scrolling and typing | Work continues. If a target changes on screen, the agent can replan. |
| `/stop`, the cursor's Stop button, or double Escape with Input Monitoring | Stops current work. The terminal remains available. |
| `/resume` | Retries the current instruction with the latest state. |
| `/quit`, Control-D or Control-C | Ends the terminal session. |

Actions already posted to macOS cannot be recalled. The agent shuts down capture between instructions. It never sends a partially received command after an interruption.

The native client looks up the app hosting the instruction prompt through the process tree and blocks agent input to that process. If the agent opens the same app, macOS launches a separate background instance and the client reuses it for the rest of that instruction. This keeps commands meant for a shell from becoming new instructions. Apps that refuse a separate instance can return `cannot_isolate_instruction_window`. This separates keyboard input only. Both instances still have access to the same files.

## Configuration

By default, both the CLI and Make read the exported variable `SKYDIVE_API_KEY`. For a key already exported as `TOKENLINK_API_KEY`, add this line to the project's Git-ignored `local.mk` so every `make live` and `make preview` uses it.

```make
SKYDIVE_API_KEY_ENV = TOKENLINK_API_KEY
```

Use only the variable name here. Keep the key itself in your environment. When using Python directly, pass `--api-key-env TOKENLINK_API_KEY` or export `SKYDIVE_API_KEY_ENV=TOKENLINK_API_KEY`. If the selected variable is unset or empty, the client omits the `Authorization` header. Servers that require credentials can reject the request.

Set the following in your shell to override `local.mk` or to use the Python CLI directly. Use a vision-capable model with a streaming Responses API endpoint. The example values are placeholders.

```sh
export SKYDIVE_BASE_URL='https://your-provider.example/v1'
export SKYDIVE_MODEL='your-vision-model'
make setup
.venv/bin/python -m agent --execute --task 'Open TextEdit and write a haiku in a new document.'
```

The endpoint can end in `/v1` or `/responses`. The client requires HTTPS outside loopback. The default Responses backend reuses an HTTPX client across visual turns, summaries, and follow-ups. It verifies TLS with the system trust store, ignores proxy settings, declines redirects, and sends `store: false`. The provider's retention policy still applies.

For a forwarded DeepSeek server with the [persistent vLLM gateway](docs/sessions.md), run `SKYDIVE_BACKEND=session make live` or pass `--backend session`. This keeps action turns in one engine request and summarizes older events in the background. It requires a loopback endpoint and `--reasoning none`. The same server can still handle ordinary Responses requests.

The client defaults to `reasoning.effort=none` on visual turns and memory summaries. The tested TokenLink `hy4-high-tps` deployment accepted `none` and rejected `adaptive` and `auto`. [DeepSeek's Responses API](https://api-docs.deepseek.com/api/create-response/) documents `none`, `low`, `high` and `max` for V4.1 Flash. Leave the default in place for that model. For an endpoint with native adaptive reasoning, set `SKYDIVE_REASONING=adaptive` or pass `--reasoning adaptive`. The client sends that setting directly.

- Omit `--execute` for preview. Omit `--task` to wait for the first terminal prompt. A noninteractive invocation runs one instruction and needs `--task`.
- Pass `--task-id ID` with a previously printed session ID to continue with its history and files. Enter a new prompt as usual. A restart preserves text memory and observes the current desktop.
- Each instruction can take up to 1,000 action turns (`--turns`) or 180 seconds (`--timeout`), whichever comes first. The timeout includes planning, compaction and completion checks and excludes time waiting for user input. To allow more time, use the CLI with a longer timeout, for example `.venv/bin/python -m agent --execute --timeout 3600`. `--budget` controls the text memory estimate.

The model can return **one to six actions per observation**, one per line. It can group predictable steps on the same target, such as selecting a field's contents, typing a query and pressing Return. Opening an app, clicking, scrolling, pressing a focus-changing key, waiting, inspecting or retrieving memory ends the batch so the next decision uses a fresh observation. The model reports completion or a blocker on a separate turn with `done` or `stop`.

The planner checks each command before dispatch and waits for its acknowledgment. If the target becomes stale, a command is invalid or an action fails, the planner discards the remainder of that response. Actions that already ran stay in history. You can interrupt at any time.

Pointer and inspection commands start with the number of a current image. Historical images are read-only. For example, `click 1 220 90` targets the desktop at (220, 90), and `click 2 220 90` uses the second image’s own pixel grid. The same rule applies to `double`, `move`, `scroll` and `inspect`. Each image has its origin at the top left. A missing image or an out-of-bounds point is rejected.

For small labels, `click 2 "Save As"` checks accessible control names first, then static captions. With no match it asks Apple Vision to locate a unique text fragment on one line. Missing or ambiguous text produces no click. The model can still use coordinates for icons, stylized text or repeated labels.

When an interaction leaves the window largely unchanged, the client can also use local text recognition to supply up to 32 short text lines and their centers. This gives the model coordinates on custom-drawn interfaces. Only the last matching image's results are reused. Recognized text can contain sensitive information or transcription errors. The model receives it as an observation, and the agent never redirects a click automatically.

The [action language](agent/actions.py) includes right clicks, dragging, relative movement and timed input. For example, `drag 2 310 400 to 2 310 200` drags within the keyboard window, `scroll 2 down` scrolls from its center and `hold shift+right 300` holds the chord for 300 ms. A key or button hold lasts at most five seconds. Cancellation releases held input. Both ends of a drag are checked before starting.

Streamed text takes precedence. If the provider sends text only in a final event, the planner uses it once after successful completion. If a completed response is blank, the planner retries up to twice with a newer frame and refreshed app state. Each attempt counts toward the turn and time limits, including in preview. A refusal, an incomplete response or a transport failure ends the instruction without an automatic retry.

### Local vLLM

For an unauthenticated server forwarded to localhost, start a session with the following command. The environment changes apply only to this invocation. A forwarded server still receives your images on the remote machine.

```sh
env -u SKYDIVE_API_KEY -u SKYDIVE_API_KEY_ENV \
  SKYDIVE_BASE_URL=http://localhost:8000/v1/responses \
  SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214 SKYDIVE_REASONING=none make live
```

On loopback the CLI checks the adjacent `/models` endpoint once. If the configured model advertises `owned_by: vllm`, the startup line shows `vLLM action grammar`. The client disables tool calls and requests temperature zero. Only action requests use constrained decoding to enforce batch size and observation boundaries. The agent still validates arguments locally.

## Writing and running code

The agent can create Mac files in an editor or shell and run code. The model chooses the tools and workflow from the current goal, prior actions and screen. A shell used for commands must be separate from the prompt running `make live`. The agent's `write`, `append` and `read` actions operate only on virtual files in task memory.

Live commands run with the permissions of that shell. Terminal output is visible to the model, and the agent records typed commands in local task history.

## How the agent sees the desktop

During an instruction, ScreenCaptureKit continuously streams the display to the local agent over a loopback WebSocket, at up to 30 fps. Consecutive byte-identical JPEGs reuse the decoded image, its normal view and the latest inspection. Each capture still has its own sequence number and timestamp. Each visual Responses request automatically includes the newest eligible frame. The model never has to request a screenshot. Only selected images go to the provider. New frames continue to arrive locally while the model generates a response.

Each visual turn gets a fresh [desktop snapshot](native/DesktopObservation.swift) alongside the image. The agent's `keyboard_target` starts empty and can differ from the user's frontmost app. Visibility distinguishes visible, covered, hidden, on another display, no window on display and unknown.

The client estimates visibility from window bounds and stacking order. Transparent regions and changes between the frame and the snapshot can affect the estimate. The `open` action resolves application names without expanding folder aliases. The process that macOS returns at launch receives background input, even when the app is installed through an alias.

Image 2 normally shows the keyboard window at up to 1,280 pixels on its long edge. The client matches the app's Accessibility focus to a window owned by that process. When focus bounds are unavailable it uses the app's frontmost normal window. Before sending pointer input it rechecks the window identity and the pixels around the target. The native client maps image pixels to global macOS points using the observed window’s bounds and addresses input to that process and window. Images from other displays can have negative global coordinates.

When available, the model receives up to 36 accessible controls and 64 short static labels, with centers in image coordinates. Scrollbars report their positions. The client also reports the window's edited flag and focused text selection offsets, character count and line index when exposed by macOS. It skips secure fields and requests no selected string. The scan is limited to 800 nodes and a nominal 80 ms. Labels can contain private document or page information. Accessibility trees can be incomplete or include obscured controls.

The full window map lists items by vertical and then horizontal position. Up to 16 labels missing since the preceding view of that window appear separately as historical data without coordinates. This comparison excludes OCR results and expires after one observation.

For direct mouse input the client also supplies a window number and window-relative position, following [winctl's hit-testing notes](https://github.com/NSExceptional/winctl#readme). These use an undocumented event field and an optional CoreGraphics symbol. Delivery can vary across apps and macOS releases. A successful dispatch alone does not establish that a control responded.

A detail inspection temporarily replaces image 2 with a crop. The display stream already captures up to 2,560 pixels on its long edge. For an inspection of the keyboard window, the [observation request](native/observation.patch) asks ScreenCaptureKit for up to 2,560 pixels on the next capture of that window, subject to its actual size and scale. The crop uses those extra samples while clicks and controls keep the normal window coordinate mapping. A major visual change or a different target cancels the inspection.

After input, the planner compares the frame's capture time with the time macOS posted the action. If a newer frame is already buffered, it is eligible immediately, even if it arrived before the command acknowledgment. Otherwise the planner waits for the stream. When capture timestamps are unavailable, it uses the next frame after acknowledgment.

After input, if the keyboard window stays the same, the client samples it until two successive views look stable, with a 650 ms polling budget. The model gets a bounding box for visible changes, separate estimated ages for the display and keyboard window and the time since the last input. It can issue `wait 200` to check again.

## Agent design

By default the agent acts on the first observation. Pass `--plan` to request a short advisory plan from the same model before the first observation. Only the action stream can send desktop input.

The model can optionally start a visual turn with a short `seen` statement to carry facts across screen changes. These reports share the task memory budget with action acknowledgments and any matching control names. The agent skips identical successive reports. Repeated notes and runs of the same acknowledged action are condensed in the prompt. The database retains each action and note.

The agent keeps up to four past views in memory for the current instruction. When a window changes substantially or the target switches, it saves the preceding normal window view, or the display if no window was available. The model sees the available turn numbers. `recall 5` adds the saved view from turn 5 to the next observation for comparison. Only current images accept commands. Historical JPEGs never enter SQLite.

In live mode, a proposed `done` triggers a separate check against the current goal, action record and images. The client recaptures the keyboard window and resumes the task if its identity changed. For verification, it can also include the last distinct view of that same window. This evidence survives minor edits and clears on a target or instruction change. Each request includes at most two current images and one historical image.

The reviewer receives neither the proposed plan nor previous review feedback. It must give evidence for the requested outcomes before a final `OK`. A bare approval or a report of missing evidence replaces the plan with temporary guidance for the next attempt. Each proposed completion costs one extra request. The check relies on the model's interpretation of the evidence.

- [Session](agent/__main__.py) listens to terminal input while the model streams. A correction cancels the request, closes the native connection and starts the new instruction with the same SQLite memory. A local interruption closes the current connection and drops pending commands.
- [Desktop](agent/desktop.py) connects to a [pinned Freefall client](https://github.com/walidboulanouar/freefall/tree/e369e3ecf6733df6e6de389d2050f487c8f361cf/app) over a private loopback WebSocket. The [patch](native/freefall.patch) keeps the visual pointer independent, excludes both cursors from screen capture and routes keyboard actions to the agent's selected process. See the [Freefall license](docs/FREEFALL-LICENSE.txt).
- [Vision](agent/vision.py) budgets images in tiles of 32 × 32 pixels. The display receives up to 768 tiles alone or 384 beside a keyboard window. The window receives up to 768 tiles when visible and 1,024 otherwise. An explicit inspection can use up to 2,048 tiles for one turn. Provider token counts can differ from these tile counts.
- [Planner](agent/loop.py) parses complete [action lines](agent/actions.py) as they arrive. It checks the latest image before dispatch and waits for a native acknowledgment. App switches, clicks and focus changes end the action batch. The next turn uses a fresh observation before typing continues. A final fragment is usable only after successful response completion.
- [Memory](agent/memory.py) pins the latest user goal. Virtual files, notes and paged history remain available across windows. The default text budget is 12,000 estimated tokens at three UTF-8 bytes each, excluding instructions, turn metadata, images and output.
- [Responses](agent/responses.py) starts a fresh request at each observation. Goal and history precede images and changing observation data, allowing a provider to reuse matching prefixes. At 75% estimated text occupancy or 64 active events, the same model summarizes older events in a text-only call. Up to 16 recent events survive within a quarter of the budget.
- [Persistent sessions](agent/persistent.py) append observations at action boundaries. The [gateway](gateway/skydive_gateway.py) keeps the request open inside vLLM. With two available slots, summarization can overlap actions starting at 80% of the model context. The next window receives a fresh observation and a compact text history. See [setup and measured results](docs/sessions.md).

The [independent research notes](https://github.com/leezhuuuuu/skydive-research/blob/main/docs/02-architecture/model-and-inference.md) inspired the visual budgets and memory design. Both backends leave KV cache management to the server and update images between generations.

## Tests and local state

Each completed, empty or failed action turn in `.state/metrics.jsonl` records its status, text source, recognized event counts and available token usage. The `planning`, `summaries` and `review` entries cover extra calls. Diagnostics omit prompts, images, raw events and exception messages.

- `capture` records display wait, window snapshot, settling and OCR times. Display capture and window capture completion use the same native session clock. `window_minus_display_ms` is positive when the window timestamp is later.
- `prefix_bytes` measures the task text before images. Check `usage.input_tokens_details.cached_tokens` for actual cache reuse when the provider reports it.
- `ttft_ms` measures time to usable text including network, queuing and any hidden reasoning. `stream_span_ms` measures the first through last text deltas. A bounded reader continues during input acknowledgments. Exact server timings appear as `server_prefill_ms` and `server_decode_ms` only when supplied as numeric durations in the HTTP `Server-Timing` header.
- `actions` records each physical command's verb, start and elapsed time, including window validation, send and acknowledgment wait when applicable. These times can overlap model output.

`make test` covers steering during a partial response, desktop observations, native command boundaries, interruption, compaction, and a 100-step memory test. `make pointer-test` exercises window visibility, Swift event routing, independent pointer movement and double Escape using synthetic windows and a recording backend. `make check` includes both suites, the [AppKit directory](tests/demo.py) and native dry-run commands using synthetic gray frames. These checks do not drive other apps or transmit desktop screenshots.

The [live benchmark](docs/benchmarks.md) has 28 independently graded tasks on a dashboard, canvas, scheduling app and native documents. It requires explicit execution and sends real screen images to your configured model.

`.state/tasks.sqlite` stores unencrypted task text, including typed strings, model observations, matched labels, previous requests and virtual files. `.state/metrics.jsonl` records the frame wait (`frame_wait_ms`), estimated image age at request time (`frame_age_ms`), time to the first parsed physical command (`first_action_ms`), image dimensions, window index and provider token counts when available. Disk history can grow over time. Screenshots stay in memory locally. The state directory, dependencies and machine-specific settings are ignored by Git.
