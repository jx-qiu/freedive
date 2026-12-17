# Skydive Local

A single visual agent for Apple silicon Macs. Describe a task in the terminal and the model chooses which applications to open, where to click, and what to type. You can change the instruction during a run or follow up after it finishes.

## Try the second pointer

Run `make cursor-demo` and move your mouse. The agent's colored pointer visits four positions on the main display independently. The demo uses generated gray frames and simulated movement. It needs no API key, takes no screenshots and posts no clicks.

In `make live`, the colored pointer shows where the agent is acting. The native client sends Quartz mouse, wheel and keyboard events directly to the target process. It leaves your physical pointer in place. To work side by side, leave the agent's window visible and use a different app. The agent's typing goes to the app it last clicked or opened, even if you switch to another app. Scrolling and hovering do not redirect its typing.

Both of you still share a desktop, clipboard and the state of each app. Editing the same field can interfere with the task. Opening an app in the background can leave it covered. The agent can target that window directly with keys, clicks and scrolling. Desktop clicks go to the window on top at the selected point. Some apps ignore background events or activate themselves in response to input.

For background clicks and typing, [synthetic focus](native/SyntheticFocus.swift) lets the app treat the intended window as key while macOS keeps routing your physical keyboard to the foreground app. The client reuses that focus across commands and held inputs. Switching targets, stopping or locking releases it. If you bring the target forward, the client leaves its real focus alone. This uses private macOS interfaces and can behave differently across apps and OS versions. See the [off-screen WebKit test](tests/focus/README.md).

For unattended tasks, `SKYDIVE_FOREGROUND=1 make live` lets the client bring the keyboard window's app forward for direct key and mouse button events. Some apps ignore shortcuts or gestures while inactive. **This can redirect your physical typing.** Use the overlay Stop button or double Escape with Input Monitoring before typing again. Leave the option unset for parallel work. Both modes use the separate pointer. An app that takes exclusive pointer control can temporarily hide your Mac's cursor.

The [operator prompt](agent/actions.py) tells the model to handle routine decisions, setup, recovery and verification itself. It can switch apps or use a different approach within your instructions. It should finish independent work before asking for help. The prompt requires clear user authorization for sending messages, purchases and deleting user data. These are instructions to the model. Live mode has no separate confirmation dialog for each action.

## Start a session

Run these commands from the project folder in a logged-in macOS desktop session. Setup uses Swift 6 Command Line Tools, Git, Make, and uv with Python 3.13. The first build downloads the pinned native client and Python dependencies.

Use a local or forwarded vLLM server running the [Skydive gateway](docs/sessions.md). Export `SKYDIVE_API_KEY` only if your endpoint requires authentication. If your key already has another variable name, [select it once](#configuration) in `local.mk`. Live and preview sessions never prompt for a key.

```sh
make doctor
make live
```

1. Check the output of `make doctor`. Enable Screen Recording and Accessibility for your terminal or the client listed by macOS in System Settings → Privacy & Security. Confirm that Screen Recording and Post events pass. Enable Input Monitoring for the global double-Escape stop shortcut. Reopen the terminal if macOS asks.
2. Run `make live`. The ignored `local.mk` on this Mac supplies the endpoint and model. The terminal shows the destination host and waits for your instruction.
3. Move the pointer onto the display you want to use. Enter an instruction and press Return. That display stays in image 1 for the entire instruction. Image 2 can show a window on another display. The agent can act independently on either image.
4. To steer the agent, return to the terminal, type the correction and press Return. The agent also waits for follow-ups after finishing. Each instruction gets a fresh set of screen observations and keeps the session's memory.

**Both `make live` and `make preview` send full-display images, task text and the agent's input state to the configured provider.** That state includes the name of the app receiving the agent's keystrokes. The provider can also receive an image of its window, even if it is covered or on another display. Recall and completion checks can include an earlier image from this instruction. Close sensitive windows and hide notifications before starting. `make live` executes background actions without asking on each action. `make preview` continues through observation-only turns and simulates the first command batch for each instruction. `make demo` runs a separate, local AppKit test with a scripted server and no desktop capture.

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
| Mac locks, the display sleeps, or you switch users | Pauses capture and input. Work resumes automatically when your desktop is active and unlocked again. |
| `/stop`, the cursor's Stop button, or double Escape with Input Monitoring | Stops current work. The terminal remains available. |
| `/resume` | Retries the current instruction with the latest state. |
| `/quit`, Control-D or Control-C | Ends the terminal session. |

Actions already posted to macOS cannot be recalled. The agent shuts down capture between instructions. It never sends a partially received command after an interruption.

In live mode, the terminal and a dismissible overlay card show the agent's final message. **Finished** includes the result after the independent check passes. **Paused** explains the blocker and what the agent needs from you. The model decides when it needs help after trying viable alternatives. Dismissing the card leaves work paused. Enter `/resume` to continue with a fresh observation or type a new instruction. Either also closes the card.

With noninteractive input, the card stays up for up to eight seconds. A request for assistance exits with status 2. The terminal retains the message and session ID for continuing with `--task-id`.

Leave `make live` running for automatic resume. On lock, the client stops capture, clears queued commands and releases held inputs. The same agent keeps its streaming context and visual history. Any response already in progress finishes without dispatching further actions. On unlock, the agent sends fresh images and a record of the interruption. It restores the keyboard target only if the same app process is still running. A manual stop stays in effect after unlock.

The [gateway](docs/sessions.md#what-persists) keeps an idle session for 24 hours by default. Set `SKYDIVE_GATEWAY_IDLE_SECONDS` on the vLLM server to change this. A lost connection, including during system sleep, can still end the session. If the session is unavailable at unlock, the agent rebuilds context from task memory and fresh images.

The native client looks up the app hosting the instruction prompt through the process tree and blocks agent input to that process. If the agent opens the same app, macOS launches a separate background instance and the client reuses it for the rest of that instruction. This keeps commands meant for a shell from becoming new instructions. Apps that refuse a separate instance can return `cannot_isolate_instruction_window`. This separates keyboard input only. Both instances still have access to the same files.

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

- Omit `--execute` for preview. Omit `--task` to wait for the first terminal prompt. A noninteractive invocation runs one instruction and needs `--task`.
- Pass `--task-id ID` with a previously printed session ID to continue with its history and files. Enter a new prompt as usual. A restart preserves text memory and observes the current desktop.
- Each instruction gets up to **10,000 turns** (`--turns`) by default, with no overall time limit. `--budget` controls the text memory estimate.
- To cap an instruction at 15 active minutes, run `make live SKYDIVE_TIMEOUT=900` or pass `--timeout 900` to the CLI. The flag overrides `SKYDIVE_TIMEOUT`. The cap includes planning, model requests, deliberate waits, compaction and completion checks. Time waiting for user input or an unlocked desktop is excluded.
- Individual display, window and model requests still have deadlines. A timeout stops the instruction and identifies what timed out. The agent never automatically replays sent input.

The model can return **zero to six actions per observation**, one per line. Ending the response immediately (EOS) requests the latest available images without sending input. For example, it can open an app, send a shortcut and type in the same response. The model reports completion or a blocker on a separate turn with `done` or `stop`.

Arguments are bare. For example, a batch can replace the contents of a focused text field and submit it.

```text
press cmd+a
type North "A" team
press enter
```

`type` inserts everything after the first space, including both quotes in this example. Backslashes and extra spaces are literal. Use `press enter` for a line break. `open` takes the entire application name, including spaces. Virtual file commands use a single-word name followed by literal text, as in `write notes First observation`.

The planner sends each complete input command as it arrives. The native client executes inputs in order while the model can keep generating and observing.

Screen changes do not cancel inputs. When a target disappears or its dimensions change, the planner can skip an affected command. The model receives feedback about that command. If native execution fails, the next observation reports `input_failed`. In either case, subsequent commands continue in order. A failed click can therefore leave a following keystroke aimed at the previous target. End the batch when later actions depend on verifying an earlier result.

The model can use the images, held inputs and pending count to decide how to recover. The cursor records the last requested position. Native error details stay local. Malformed DSL ends the batch. The native queue allows 12 waiting commands. Overflow stops the instruction.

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

`mouse1`, `mouse2` and `mouse3` mean left, right and middle. Multiple keys and one mouse button can stay down at once. A move with the button down drags. `delta DX DY` moves relative to the agent cursor and `scroll DX DY` scrolls there. Positive values go right and down. Use `move N X Y` to establish the cursor on an image first. Release held inputs before switching targets. Opening an app, stopping, locking or disconnecting releases them automatically.

`press shift+right` taps a chord. `hold shift+right 300` holds it for 300 ms. Timed holds last up to five seconds and occupy the native input queue. Use `down` and `up` to interleave other inputs. A single `drag 2 310 400 to 2 310 200` also works when both endpoints are known.

The planner dispatches complete lines as they arrive and waits for a successful end event before using a final fragment. Every turn counts toward the turn and time limits, including turns with no commands in live mode or preview. A transport failure ends the instruction without replaying commands.

## Writing and running code

The agent can create Mac files in an editor or shell and run code. The model chooses the tools and workflow from the current goal, prior actions and screen. A shell used for commands must be separate from the prompt running `make live`. The agent's `write`, `append` and `read` actions operate only on virtual files in task memory.

Live commands run with the permissions of that shell. Terminal output is visible to the model, and the agent records typed commands in local task history.

## How the agent sees the desktop

During an instruction, ScreenCaptureKit captures the display and the current keyboard window independently at up to 30 fps. The display streams over a loopback WebSocket. One decoder works off the event loop and keeps only the newest pending JPEG. This lets stop signals and input errors through during image processing. The [native window stream](native/WindowStream.swift) encodes in parallel and sends the selected sample over loopback when the agent observes or validates a target. A change of app, window or bounds replaces that stream.

The model receives observations at turn boundaries. Matching JPEGs can reuse decoded pixels and rendered views. When the image, target and geometry are unchanged, the agent can send a short text marker for that slot. Capturing new frames locally during generation and input adds no images to the current generation.

The agent's `keyboard_target` starts empty and can differ from the user's frontmost app. The `open` action resolves application names without expanding folder aliases. The process that macOS returns at launch receives background input, even when the app is installed through an alias.

Image 2 normally shows the keyboard window at up to 1,280 pixels on its long edge. The client matches the app's Accessibility focus to a window owned by that process. When focus bounds are unavailable it uses the app's frontmost normal window. Before sending pointer input it rechecks the window identity and image dimensions. The native client maps image pixels to global macOS points using the observed window’s bounds and addresses input to that process and window. Images from other displays can have negative global coordinates.

The model reads controls, text and selection state from the images. The [observation builder](agent/loop.py) sends only `keyboard_target`, held keys and buttons (`held`), unfinished command count (`pending`) and any `input_failed` flag as desktop state. Action prompts also include the last requested cursor location (`cursor N X Y`) when it maps to a current image. Both the action model and the completion reviewer use the images to check results.

The [Mac client](native/DesktopObservation.swift) uses read-only Accessibility queries for window validation. macOS still requires permission to post events. Shortcuts and clicks go through the app’s own event handling. Window visibility guides capture and image resolution. The Safari benchmark checks the foreground app before typing. These details and the current turn count and limit stay local. App names and other information visible in the screenshots can still be read by the model.

`type` sends a key-down and key-up pair for each character the active keyboard layout can produce in one stroke, including Shift and Option combinations. Other characters use Unicode events individually. Release any held modifiers or overlapping keys before typing. The receiving app can apply its own smart quotes and autocorrection, and long lines may take time to appear.

For direct mouse input the client also supplies a window number and window-relative position, following [winctl's hit-testing notes](https://github.com/NSExceptional/winctl#readme). These use an undocumented event field and an optional CoreGraphics symbol. Delivery can vary across apps and macOS releases. A successful dispatch alone does not establish that a control responded.

A detail inspection temporarily replaces image 2 with a crop. The display stream already captures up to 2,560 pixels on its long edge. For an inspection of the keyboard window, the [observation request](native/freefall.patch) asks ScreenCaptureKit for up to 2,560 pixels on the next capture of that window, subject to its actual size and scale. The crop uses those extra samples while pointer actions keep the normal window coordinate mapping. Inspection follows changes to the content and resets if the target or its dimensions change.

At the end of a generation the planner uses the newest available images, even if they predate the last input. It never waits for an action acknowledgment or a redraw. The client waits for the first frame at startup. Consecutive observations can show the same frame. A stalled window stream can still trigger a capture refresh independently of input.

`timer MS` starts or replaces one countdown in milliseconds. `timer 0` cancels it. The countdown starts when the planner reads the complete line. Inputs, inference and observations continue immediately. For example, `timer 1000` followed by `press a` in the same batch sends the key right away.

Each observation shows the time remaining. The first observation at or after the deadline adds `timer: expired` once. To act after expiry, end the batch and check subsequent observations. The timer never schedules input or interrupts a generation. It survives context compaction and automatic unlock recovery. A new instruction starts without a timer. The task history records timer starts, cancellations and expiry so the reviewer can check their order against sent inputs.

The model gets separate estimated ages for the display and keyboard window and the time since the last input was sent. By default it ends the batch to observe immediately, even if earlier inputs are still pending. The [paired Safari benchmark](docs/phase2b.md) measures observation latency, image age and verified task completion.

## Agent design

By default the agent acts on the first observation. Pass `--plan` to request a short advisory plan from the same model before the first observation. Only the action stream can send desktop input.

The model can optionally start a visual turn with a short `seen` statement to carry facts across screen changes. The agent skips identical successive reports. SQLite records commands as `sent` on dispatch. A sent command does not prove that the app acted on it. The live model already has its own output, so incremental updates skip echoes of commands, observations and notes. They still include retrieval results and feedback. Rebuilt context windows and completion reviews include the action history with repeated entries grouped. Only explicit `history` pages need event IDs for pagination.

The agent keeps up to four past views in memory for the current instruction. When a window changes substantially or the target switches, it saves the preceding normal window view, or the display if no window was available. The model gets the available past turn numbers when the list changes or a fresh context starts. `recall 5` adds the saved view from turn 5 to the next observation for comparison. Only current images accept commands. Historical JPEGs never enter SQLite.

In live mode, a proposed `done` triggers a separate check against the current goal, action record and images. The client recaptures the keyboard window and resumes the task if its identity changed. For verification, it can also include the last distinct view of that same window. This evidence survives minor edits and clears on a target or instruction change. Each request includes at most two current images and one historical image.

The reviewer receives neither the proposed plan nor previous review feedback. It must give evidence for the requested outcomes before a final `OK`. On rejection, the next action request gets only the reviewer's closing reason, capped at 512 characters. A bare approval produces a missing-evidence notice. Each proposed completion costs one extra request. The check relies on the model's interpretation of the evidence.

- [Session](agent/__main__.py) listens to terminal input while the model streams. A correction cancels the request, closes the native connection and starts the new instruction with the same SQLite memory. A local interruption closes the current connection and drops pending commands.
- [Desktop](agent/desktop.py) connects to a [pinned Freefall client](https://github.com/walidboulanouar/freefall/tree/e369e3ecf6733df6e6de389d2050f487c8f361cf/app) over a private loopback WebSocket. The [patch](native/freefall.patch) keeps the visual pointer independent, excludes both cursors from screen capture and routes keyboard actions to the agent's selected process. See the [Freefall license](docs/FREEFALL-LICENSE.txt).
- [Vision](agent/vision.py) budgets images in tiles of 32 × 32 pixels. The display receives up to 768 tiles alone or 384 beside a keyboard window. The window receives up to 768 tiles when visible and 1,024 otherwise. An explicit inspection can use up to 2,048 tiles for one turn. Provider token counts can differ from these tile counts.
- [Planner](agent/loop.py) parses complete [action lines](agent/actions.py) as they arrive. A final fragment is usable only after successful response completion.
- [Memory](agent/memory.py) pins the latest user goal. Virtual files, notes and paged history remain available across windows. The default text budget is 12,000 estimated tokens at three UTF-8 bytes each, excluding instructions, turn metadata, images and output.
- [Persistent sessions](agent/persistent.py) append observations at generation boundaries. The [gateway](gateway/skydive_gateway.py) keeps the request open inside vLLM. With two available slots, summarization can overlap actions starting at 80% of the model context. The next window receives a fresh observation and a compact text history. See [setup and measured results](docs/sessions.md).

The [independent research notes](https://github.com/leezhuuuuu/skydive-research/blob/main/docs/02-architecture/model-and-inference.md) inspired the visual budgets and memory design. The gateway leaves KV cache management to vLLM. Each plan, summary and completion review uses a separate stream so its output cannot dispatch desktop input.

## Tests and local state

Each turn in `.state/metrics.jsonl` records its status, text source, recognized event counts and available token usage. Observation-only turns have status `ok` and an empty action list. `timer_ms` records the last timer setting in a turn, including zero for cancellation. `timer_remaining_ms` records the countdown shown to the model, with zero for expiry. The `planning`, `summaries` and `review` entries cover extra calls. Diagnostics omit prompts, images, raw events and exception messages.

- `capture` records display wait, window snapshot time and dropped display frames. Display capture and window capture completion use the same native session clock. `window_minus_display_ms` is positive when the window timestamp is later.
- `prefix_bytes` measures the text history appended before images. `context_before` and `context_tokens` give the window occupancy before and after the turn. `images_sent` and `jpeg_bytes_sent` count the uploaded images.
- `ttft_ms` includes network and queue time. `stream_span_ms` measures the first through last text deltas. A bounded reader continues during command validation. `render_ms` measures the gateway's input rendering time.
- `actions` records each physical command's verb, start and elapsed time, including window validation and sending when applicable. These times can overlap model output and exclude native execution.

`make test` covers steering during a partial response, desktop observations, native command boundaries, interruption, compaction, and a 100-step memory test. `make pointer-test` exercises window visibility, Swift event routing, independent pointer movement and double Escape using synthetic windows and a recording backend. `make check` includes both suites, the [AppKit directory](tests/demo.py) and native dry-run commands using synthetic gray frames. These checks do not drive other apps or transmit desktop screenshots.

The [live benchmark](docs/benchmarks.md) has 28 independently graded tasks on a dashboard, canvas, scheduling app and native documents. It requires explicit execution and sends real screen images to your configured model.

`.state/tasks.sqlite` stores unencrypted task text, including typed strings, model observations, previous requests and virtual files. `.state/metrics.jsonl` records the frame wait (`frame_wait_ms`), estimated image age at request time (`frame_age_ms`), time to the first parsed physical command (`first_action_ms`), image dimensions, window index and provider token counts when available. Disk history can grow over time. Screenshots stay in memory locally. The state directory, dependencies and machine-specific settings are ignored by Git.
