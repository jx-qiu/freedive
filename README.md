# Skydive Local

A single visual agent for Apple silicon Macs. Describe a task in the Skydive panel and the model chooses which applications to open, where to click, and what to type. You can change the instruction during a run or follow up after it finishes.

## Foreground control

`make live` gives the agent the Mac’s real pointer and keyboard for the instruction. It sees each active display, brings apps forward, and clicks the visible desktop. macOS resolves menus, overlapping windows, dialogs and keyboard focus. Leave the desktop to the agent while it works.

**Move the mouse, click, scroll or press a key to take over.** The client drops pending commands and releases held inputs. Choose **Resume** in the panel to hand control back. Escape also stops input on the first press.

The [operator prompt](agent/actions.py) tells the model to handle routine decisions, setup, recovery and verification itself. It can switch apps or use a different approach within your instructions. It should finish independent work before asking for help. The prompt requires clear user authorization for sending messages, purchases and deleting user data. These are instructions to the model. Live mode has no separate confirmation dialog for each action.

## Start a session

Run these commands from the project folder in a logged-in macOS desktop session. Setup uses macOS 14 or newer, Swift 6 Command Line Tools, Make and uv with Python 3.13. The native client builds from this checkout.

Use a local or forwarded vLLM server running the [Skydive gateway](docs/sessions.md). Export `SKYDIVE_API_KEY` only if your endpoint requires authentication. If your key already has another variable name, [select it once](#configuration) in `local.mk`. Live and preview sessions never prompt for a key.

```sh
make doctor
make live
```

1. Enable Screen Recording, Accessibility and Input Monitoring for the terminal or client identified in System Settings → Privacy & Security. Check all three with `make doctor`. Input Monitoring is required for live takeover.
2. Run `make live`. The ignored `local.mk` on this Mac supplies the endpoint and model. The native panel shows the destination host and waits for your instruction. When launched from a foreground terminal, the controller tries to minimize its focused window and restores that window on quit.
3. Type or paste an instruction, then press Return or click **Run**. A multiline paste stays together as one instruction, even when it ends with a newline. The panel disappears before capture and input begin. Image 1 is the main display. Each other active, unmirrored display gets its own numbered image. A layout change pauses control. Use **Resume** to capture the new layout.
4. To steer the agent, take over and type a correction in the panel. Each new instruction gets fresh observations and keeps the session’s text memory.

**Both `make live` and `make preview` send images of every active display, task text and input state to the configured provider. They also save screenshots and conversations locally in `.state/runs/`.** Hide sensitive material and notifications on all monitors before starting. An inspected region or historical image may also be sent. Use the [current gateway](docs/sessions.md) so requests with more than three images can be processed.

`make preview` simulates actions and ends after the first command batch. In terminals that support bracketed paste, press Return after pasting to submit the whole instruction. `make demo` runs a local AppKit fixture and scripted model without desktop capture.

### Example conversation

Submit each line as a separate instruction in the panel. To interrupt a run, press Escape first.

```text
Open Calculator, calculate 27 times 43, then put the result in a new TextEdit document.
Include the original expression on the same line.
把上一行改成中文说明，先不要保存。
```

| Input | Behavior |
| --- | --- |
| New instruction | Starts from a fresh observation of all displays. Earlier instructions remain in history. |
| Physical mouse movement, clicks, scrolling or key presses | Pauses capture and input until you choose **Resume** or enter a new instruction. |
| Mac locks, the display sleeps, or you switch users | Pauses capture and input. Work resumes automatically when your desktop is active and unlocked again. |
| Escape during execution | Pauses current work and brings back the panel. |
| **Resume** or `/resume` | Continues the current run with fresh observations and the same remaining turn and time budgets. |
| **Quit** or `/quit` | Ends the live session. |

Actions already posted to macOS cannot be recalled. The agent shuts down capture between instructions. It never sends a partially received command after an interruption.

In interactive live mode, the panel returns after capture and input have stopped. It leaves the current app in focus until you click the panel. **Finished** includes the result after the independent check passes. **Paused** explains the blocker and what the agent needs from you. The model decides when it needs help after trying viable alternatives. Click **Resume** to continue a paused or interrupted task with a fresh observation, or type a new instruction.

With noninteractive input, a result card stays up for up to eight seconds. A request for assistance exits with status 2. The terminal retains the message and session ID for continuing with `--task-id`.

Leave `make live` running to resume in place. A manual pause, a request for help from the model, and a Mac lock all suspend capture, discard queued commands and release held inputs. The desktop process, agent, inference context, visual history and run directory stay open. In-flight replies drain without dispatching further actions. Resume sends fresh images and a record of the interruption. Unlocking the Mac clears only the lock. A manual pause still requires **Resume**. A new instruction starts a separate run with the existing task memory.

The [gateway](docs/sessions.md#what-persists) keeps an idle session for 24 hours by default. Set `SKYDIVE_GATEWAY_IDLE_SECONDS` on the vLLM server to change this. If the connection expires during a pause, resume rebuilds context from task memory and fresh images in the same run.

The interactive controller uses Accessibility to minimize the foreground launcher's focused window and restore it on exit. If the foreground app is outside its process tree or the window cannot be minimized, it leaves it alone. The panel hides before execution. Live mode ignores terminal input and discards pending keystrokes on exit so they cannot run later in the launching shell.

## Configuration

By default, both the CLI and Make read the exported variable `SKYDIVE_API_KEY`. For a key already exported as `TOKENLINK_API_KEY`, add this line to the project's Git-ignored `local.mk` so every `make live` and `make preview` uses it.

```make
SKYDIVE_API_KEY_ENV = TOKENLINK_API_KEY
```

Use only the variable name here. Keep the key itself in your environment. When using Python directly, pass `--api-key-env TOKENLINK_API_KEY` or export `SKYDIVE_API_KEY_ENV=TOKENLINK_API_KEY`. If the selected variable is unset or empty, the client omits the `Authorization` header. Servers that require credentials can reject the request.

All inference goes through the [persistent vLLM gateway](docs/sessions.md). Set the served model and forwarded address in `local.mk` or export them in your shell. For example, to use the CLI directly in preview mode, run

```sh
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
make setup
.venv/bin/python -m agent --task 'Open TextEdit and write a haiku in a new document.'
```

The client connects to `/v1/skydive` over WebSocket on loopback. You can also provide the full WebSocket URL. An existing base URL ending in `/v1/responses` resolves to the same gateway. A forwarded server receives your images on the remote machine. If the gateway is unavailable, the instruction stops.

- Omit `--execute` for preview. Omit `--task` for the live instruction panel or preview terminal prompt. A noninteractive invocation runs one instruction and needs `--task`.
- Pass `--task-id ID` with the session ID shown in the panel or terminal to continue with its history and files. Enter a new prompt as usual. A restart preserves text memory and observes the current desktop.
- Each instruction gets up to **10,000 turns** (`--turns`) by default, with no overall time limit. `--budget` controls the text memory estimate.
- To cap an instruction at 15 active minutes, run `make live SKYDIVE_TIMEOUT=900` or pass `--timeout 900` to the CLI. The flag overrides `SKYDIVE_TIMEOUT`. The cap includes planning, model requests, deliberate waits, compaction and completion checks. Time waiting for user input or an unlocked desktop is excluded.
- Individual display and model requests still have deadlines. A timeout stops the instruction and identifies what timed out. The agent never automatically replays sent input.

The model can return **zero to six actions per observation**, one per line. Ending the response immediately (EOS) requests the latest available images without sending input. For example, it can open an app, send a shortcut and type in the same response. The model reports completion or a blocker on a separate turn with `done` or `stop`.

Arguments are bare. For example, a batch can replace the contents of a focused text field and submit it.

```text
press cmd+a
type North "A" team
press enter
```

`type` inserts everything after the first space, including both quotes in this example. Backslashes and extra spaces are literal. Use `press enter` for a line break. `open` takes the entire application name, including spaces. Virtual file commands use a single-word name followed by literal text, as in `write notes First observation`.

The planner sends each complete input command as it arrives. The native client executes inputs in order while the model can keep generating and observing.

Screen content can change while a batch is in progress. A failed click can leave the next keystroke aimed at the previous control. End a batch when later actions depend on verifying an earlier result. The next observation lists failed actions and error codes in `input_failed`. Malformed DSL ends the batch.

The client acknowledges completed commands. When 12 commands are outstanding the producer waits for capacity. The native FIFO continues executing while the model observes and streams. Each observation reports the pointer position measured by macOS, even while commands are pending. If the position is unavailable, the observation omits it. Relative gestures use the preceding queued destination internally until the queue drains.

Absolute pointer and inspection commands start with the number of a current image. Historical images are read-only. For example, `click 1 220 90` targets the desktop at (220, 90), and `click 2 220 90` uses the second image’s own pixel grid. The same rule applies to `double`, `move` and `inspect`. Each image has its origin at the top left. A missing image or an out-of-bounds point is rejected.

The model locates targets visually and clicks by pixel coordinates. For small targets it can request a higher-resolution crop with `inspect 2 120 80 320 240`, then click in the new image.

The [action language](agent/actions.py) supports persistent keyboard and mouse input across turns. For example, the model can begin a modified drag in one turn.

```text
move 2 310 400
down shift
down mouse1
```

On a later turn it can adjust the drag and release both inputs.

```text
delta 0 -200
up mouse1
up shift
```

`mouse1`, `mouse2` and `mouse3` mean left, right and middle. Multiple keys and one mouse button can stay down at once. A move with the button down drags. `delta DX DY` moves relative to the cursor and `scroll DX DY` scrolls there. Positive values go right and down. Use `move N X Y` to establish the cursor on an image first. Release held inputs before switching targets. Opening an app, stopping, locking or disconnecting releases them automatically.

`press shift+right` taps a chord. `hold shift+right 300` holds it for 300 ms. Timed holds last up to five seconds and occupy the native input queue. Use `down` and `up` to interleave other inputs. A single `drag 2 310 400 to 2 310 200` also works when both endpoints are known.

The planner dispatches complete lines as they arrive and waits for a successful end event before using a final fragment. Every turn counts toward the turn and time limits, including turns with no commands in live mode or preview. A transport failure ends the instruction without replaying commands.

## Writing and running code

The agent can create Mac files in an editor or shell and run code. The model chooses the tools and workflow from the current goal, prior actions and screen. Interactive live mode receives instructions only through the panel. The shell that launched `make live` is busy, so use a separate shell for commands. Other windows of the same app can receive normal keyboard input. The agent's `write`, `append` and `read` actions operate only on virtual files in task memory.

Live commands run with the permissions of that shell. Terminal output is visible to the model, and the agent records typed commands in local task history.

## How the agent sees the desktop

[ScreenCaptureKit](native/Client/Capture.swift) streams each active display independently at up to 30 fps, with a long edge of up to 2,560 pixels. The [Swift renderer](native/Client/ImageRenderer.swift) uses Core Image on Metal to resize each new frame, encode the model JPEG and produce a 128 × 80 grayscale thumbnail for change detection. It retains the latest source frame for high-resolution inspections. At turn boundaries, Python forwards the JPEG bytes without decoding them, even while earlier inputs are queued.

The [observation builder](agent/loop.py) labels each display with its image size and estimated age. The model sees held keys and buttons, queue depth, any input failure, the pointer location when available, and the time since the last input. It reads app names and controls from the images.

The model specifies coordinates in local image pixels. [Display mapping](native/Client/Display.swift) converts those points to global Quartz coordinates using the display’s origin and scale. An `inspect` request appends a detailed, actionable view of the region on the next turn. All displays keep their usual numbers. To drag between displays, use `move`, `down mouse1`, a `move` on the destination display and `up mouse1`.

The [executor](native/Client/InputExecutor.swift) posts tagged events to the system HID stream. Literal typing uses layout-aware keystrokes with Unicode fallback. The [event tap](native/Client/Takeover.swift) ignores the agent’s own tagged events and yields to physical input.

`wait MS` inserts a delay of 1 to 10,000 milliseconds into the native input queue. For example, this sequence gives the first keypress at least half a second to take effect.

```text
press a
wait 500
press b
```

The delay starts when the wait reaches the front of the queue, after earlier commands finish. Later inputs follow in order, even if they arrive in another turn. Consecutive waits add up. Each wait counts toward the batch limit and stays in `pending` until it finishes. Stopping the task or locking the desktop cancels the delay and discards queued inputs.

Generation and observation continue during a wait. To check the screen before deciding what to send next, end the response. The agent checks completion only after observing an empty queue.

See the [historical Safari benchmark](docs/phase2b.md) for earlier measurements of observation latency and task completion.

## Agent design

By default the agent acts on the first observation. Pass `--plan` to request a short advisory plan from the same model before the first observation. Only the action stream can send desktop input.

To observe again without acting, the model ends its response immediately (EOS). This adds no entry to task memory. The model can explicitly save a fact with `note FACT`. SQLite records commands as `sent` on dispatch. A sent command does not prove that the app acted on it.

The live model already has its own output, so incremental updates skip echoes of commands and notes. They still include retrieval results and feedback. Rebuilt context windows and completion reviews preserve the action syntax, group repeated command sequences and keep one copy of repeated errors. Explicit `history` pages include event IDs for pagination.

The agent keeps up to four past images in memory. When the scene changes substantially, it saves the prior view of the display with the largest change. `recall 5` adds the saved view from turn 5 for comparison. Historical images are read-only and stay out of SQLite.

In live mode, a proposed `done` triggers a fresh observation of every display and a separate check against the goal and action record. Verification can also include one earlier view of a display.

The reviewer receives neither the proposed plan nor previous review feedback. It must give evidence for the requested outcomes before a final `OK`. On rejection, the next action request gets only the reviewer's closing reason, capped at 512 characters. A bare approval produces a missing-evidence notice. Each proposed completion costs one extra request. The check relies on the model's interpretation of the evidence.

- [Session](agent/__main__.py) reads live instructions from an idle-only [nonactivating panel](native/Client/InstructionPanel.swift) over a private pipe. It keeps the launcher quiet while working. Terminal preview and noninteractive `--task` calls work independently of the panel.
- [Desktop](agent/desktop.py) exchanges JSON messages and JPEGs with the [Swift client](native/Client/Client.swift) over private process pipes. The keyboard layout and input implementation incorporate code from [Freefall](docs/FREEFALL-LICENSE.txt).
- [Capture](native/Client/Capture.swift) gives each display up to 1,536 tiles of 32 × 32 pixels. Connecting another display leaves the existing views at the same resolution. An inspection can use up to 2,048 additional tiles. [Vision](agent/vision.py) maps those views back to the capture grid. Provider token counts can differ from tile counts.
- [Planner](agent/loop.py) parses complete [action lines](agent/actions.py) as they arrive. A final fragment is usable only after successful response completion.
- [Memory](agent/memory.py) pins the latest user goal. Virtual files, notes and paged history remain available across windows. The default text budget is 12,000 estimated tokens at three UTF-8 bytes each, excluding instructions, turn metadata, images and output.
- [Persistent sessions](agent/persistent.py) append observations at generation boundaries. The [gateway](gateway/skydive_gateway.py) keeps the request open inside vLLM. With two available slots, summarization can overlap actions starting at 80% of the model context. The next window receives a fresh observation and a compact text history. See [setup and measured results](docs/sessions.md).

The [independent research notes](https://github.com/leezhuuuuu/skydive-research/blob/main/docs/02-architecture/model-and-inference.md) inspired the visual budgets and memory design. The gateway leaves KV cache management to vLLM. Each plan, summary and completion review uses a separate stream so its output cannot dispatch desktop input.

## Tests and local state

Every live and preview instruction creates a directory under `.state/runs/<session>/` when inference starts. To find the latest run, use `ls -td .state/runs/*/ | head -1`. Each numbered JSON file records one request, including planning, actions, summaries and completion checks. The number is the request order. Use `turn` for the agent turn and `task` to group instructions. The `trace` paths in `.state/metrics.jsonl` are relative to `.state/`.

Follow `previous` to reconstruct a streaming context. Each fresh context begins with `system`. Each update contains `prefix`, numbered image labels and JPEGs in model order, then `prompt`. The JPEGs include all display views, inspection crops and recalled images. Slots in `reused_slots` receive an unchanged-image label and refer to earlier pixels. Their files share storage through hard links. The `output` field preserves the model reply, including partial text on interruption. Check the action metrics to see which inputs were dispatched.

The client appends new turns to `.state/metrics.jsonl` at each pause and when the run ends. Turn numbers continue across resumes, including interrupted model requests. Each turn records its status, text source, recognized event counts and available token usage. Observation-only turns have status `ok` and an empty action list. Each `wait` action records the requested delay in `wait_ms`. Its `elapsed_ms` measures the time to send the command. The `planning`, `summaries` and `review` entries cover extra calls. The metrics file omits prompts, image bytes, raw events and exception messages.

- `displays` records each display ID, frame number, resolution, capture timestamp and estimated age. `encode_ms` measures native resizing, JPEG encoding and thumbnail generation. `capture.snapshot_ms` measures the request through receipt of all selected images and thumbnails.
- `prefix_bytes` measures the text history appended before images. `context_before` and `context_tokens` give the window occupancy before and after the turn. `images_sent` and `jpeg_bytes_sent` count the uploaded images.
- `ttft_ms` includes network and queue time. `stream_span_ms` measures the first through last text deltas. A bounded reader continues during command validation. `render_ms` measures the gateway's input rendering time.
- `actions` records each queued command’s verb, dispatch timing and pointer display ID. Its `native` result has a session-local ID and status. For finished inputs it records `started` and `finished` on the capture clock, `queue_ms`, `execution_ms` and a code on failure. `completed` means the native executor finished. The receiving app may still ignore the input. Other outcomes are `failed`, `simulated`, `interrupted` and `unconfirmed`.
- `capture.pending` counts outstanding commands at observation time. `rejections` records malformed command line numbers and categories, omitting the rejected text. A turn with only rejected commands has status `rejected`. A valid empty response remains `ok`.

`make test` covers steering during a partial response, desktop observations, native command boundaries, interruption, compaction, and a 100-step memory test. `make pointer-test` checks display geometry, tagged Quartz events, takeover, held input and cancellation with a recording backend. `make check` includes both suites, the [AppKit directory](tests/demo.py) and native dry-run commands on two synthetic displays. These checks do not drive other apps or transmit desktop screenshots.

The [live benchmark](docs/benchmarks.md) has 28 independently graded tasks on a dashboard, canvas, scheduling app and native documents. It requires explicit execution and sends real screen images to your configured model.

`.state/tasks.sqlite` stores task text, including typed strings, notes, previous requests and virtual files. `.state/metrics.jsonl` records the frame wait (`frame_wait_ms`), estimated image age at request time (`frame_age_ms`), time to the first parsed physical command (`first_action_ms`), image dimensions, window index and provider token counts when available. Files under `.state/` are unencrypted and retained until deleted. Traces exclude transport headers but can contain sensitive information visible on screen or in messages. Git ignores the state directory, dependencies and machine-specific settings.
