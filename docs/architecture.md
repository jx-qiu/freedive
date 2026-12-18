# How freedive works

The Mac captures displays and executes inputs. The [WebSocket service](../server/service.py) and [agent](../agent/loop.py) run inside the vLLM API process. They decode video, prepare observations, manage task history and check the model’s commands. One agent controls all displays.

```text
Mac (Swift + Python)      WebSocket TCP 80          vLLM API process
ScreenCaptureKit   ────── H.264 per display ──────▶ decoded frames ──▶ session cache
                                                          │                 │
                                                          ▼                 ▼
panel, receipts    ────── JSON control ───────────▶ agent loop ──────▶ model adapter
                                                                            │
Quartz executor    ◀───── JSON control ──────────── parser ◀─ command text ─┘
```

A **turn** pairs a desktop observation with one model reply. A **session** can span many turns and multiple user instructions.

Run `make doctor` to check the Mac and exercise this path with two synthetic displays. The Mac simulates the model’s click and sends a receipt back to the server. Your desktop stays private during the check.

## Follow a live instruction

### 1. Read the goal

The [Mac client](../transport/client.py) opens a [WebSocket](websocket.md) and displays the server’s model and retention settings. It sends the instruction from the [panel](../native/Client/InstructionPanel.swift) or preview terminal and the display layout as a JSON message. The panel hides before the agent starts work. [The agent loop](../agent/loop.py) normally asks the model for actions on the first observation. With `--plan`, it first requests a short text plan. Only the action stream can drive the desktop.

### 2. Capture the desktop

[ScreenCaptureKit](../native/Client/Capture.swift) captures each active, unmirrored display at up to 30 frames per second. [VideoToolbox](../native/Client/VideoEncoder.swift) encodes H.264 in hardware. The [Mac sender](../transport/link.py) sends each encoded frame with its [metadata](../transport/media.py) in one binary WebSocket message. Each frame carries the display ID, sequence number, capture time and sampled input state. On idle displays the Mac repeats frames and records when ScreenCaptureKit last confirmed unchanged pixels.

The server decodes video continuously. [RemoteScreen](../server/screen.py) uses NVDEC and CUDA by default for video, scaled model views and 128 × 80 grayscale thumbnails. Each display has its own decoder and a separate CUDA stream for resizing, thumbnails and crops. Idle repeats share the processed image. A close-up reads the full decoded frame on demand.

| View | Size limit | Purpose |
| --- | --- | --- |
| Source frame | 2,560 pixels on the long edge | Map coordinates and sample close-ups |
| Each display | 1,536 tiles of 32 × 32 pixels | Show the entire display, main display first |
| Optional close-up | 2,048 additional tiles | Show a detailed region for the next turn |

Each display has its own size allowance. The server counts tiles to decide how much to resize an image. The model counts visual tokens separately.

### 3. Send the observation

The [embedded adapter](../gateway/embedded.py) keeps a single vLLM request open across turns. Two in-memory queues carry observations and replies between the agent and the adapter. The adapter passes GPU embedding descriptors to vLLM by default and appends observations between replies through vLLM's `StreamingInput`. The engine and GPU workers still handle model execution.

The first turn includes the operating instructions, current goal, text history, numbered images and display sizes. Later turns add new events and images. They repeat display sizes when the display count or dimensions change. The model sees the measured cursor when available, plus any held inputs and native input failures.

If an image's number, display, crop, dimensions and RGB pixels match the previous turn, the agent sends an “unchanged” label to the model. The Mac continues streaming video. The agent includes full views after a pause, at the start of a new context and for explicitly recalled images.

The [vision pipeline](vision.md) sends selected RGB images to vLLM on demand for Hy4 Flash. DeepSeek defaults to computing GPU embeddings while the model generates the preceding reply. Its optional `prepare` mode prepares image patches on the CPU. Each session caches its own results. DeepSeek's default mode submits missing images in parallel to an encoder pool shared by all sessions, with one replica per local vLLM GPU.

### 4. Act while the reply is arriving

The model can send up to six [action lines](actions.md) per reply. The [parser](../agent/actions.py) checks each line as it arrives. If a final line lacks a newline, the agent waits for the gateway to confirm success before using it. A connection failure stops the instruction without replaying earlier inputs.

For a click, the [server](../agent/vision.py) converts the model’s image coordinates into capture pixels and sends the command with its source display, frame sequence and action ID over the same WebSocket. [Swift](../native/Client/Display.swift) uses the display's scale and origin to convert those pixels into global macOS coordinates. The [input executor](../native/Client/InputExecutor.swift) posts tagged Quartz events in order. For typing, it uses the current keyboard layout with a Unicode fallback.

After an action the next turn selects the latest decoded frames immediately. The server reports elapsed time since the last observation and the latest input dispatch using its monotonic clock. Each display carries the input sequence that the Mac had processed when it confirmed that sample. This lets the model tell which displays cover the last input even when video arrives ahead of its receipt. The application may still be rendering its response.

A reply consisting entirely of period lines requests a passive observation. The server checks for a change to any full display view or an input failure since the last observation, then waits up to 250 ms if neither has arrived. Unchanged frames and successful receipts do not end or extend this interval. Pausing clears timing and ordering state.

Receipts and frame alignment feed [timing diagnostics](development.md#find-the-source-of-a-delay). Neither controls frame selection. The server limits the input FIFO to 12 outstanding commands. At capacity, sending the next command waits for a slot. For relative gestures, the executor follows the last queued pointer destination until the sampled cursor reflects that command.

The Mac acknowledges a [timed hold](actions.md#open-apps-and-type) when it posts the press. It schedules the release locally using a monotonic clock, so the queue can continue and the model can observe while the input is down. Automatic release updates `held` on the video stream without issuing a second receipt. An explicit `drag` still runs as one gesture in the queue.

### 5. Check the result

The model can request another observation, send more actions, ask for help with `stop`, or report success with `done`. On `done`, the agent waits for outstanding inputs to finish and returns the model's answer without another screenshot or independent review. In the search example, the model should check the results heading before claiming success.

## What happens on interruption?

The [event tap](../native/Client/Takeover.swift) recognizes the agent's tagged events and pauses live control on physical input. A [desktop lock](../native/Client/DesktopAccess.swift) also suspends capture and execution. The [native client](../native/Client/Client.swift) clears the queue and releases held keys and buttons. It cannot take back events already posted to macOS.

On resume, the Mac sends a fresh layout with a new sequence of frames. A counter (`epoch`) increments each time capture starts and lets both sides discard old frames, actions and receipts. The agent discards unsent commands and checks its inference window. It sends an interruption notice, recent dispatch records and fresh images, rebuilding context from task memory if the window expired.

Loss of the WebSocket connection ends control. The Mac releases held inputs locally. The server also stops if a display delivers no usable video for eight seconds during active control. Check the desktop before [starting another session](usage.md).

## How long tasks fit in memory

The agent keeps three kinds of history with different lifetimes.

| History | What it keeps | When it changes |
| --- | --- | --- |
| Model context | The conversation and images in the active vLLM request | A new context starts after compaction or recovery from an expired request. |
| [Visual history](../agent/vision.py) | Up to four earlier views in process memory | On a substantial scene change, the agent saves the previous view of the display that changed most. |
| [Task memory](../agent/memory.py) | The goal, prior requests, actions, notes, virtual files and summaries in SQLite | Each new instruction becomes the current goal. With `FREEDIVE_STATE_DIR` on the server, a later session can reopen it using `--task-id`. Otherwise it lives in memory for one connection. |

Within one context, Python sends retrieved text and feedback without repeating the model's own commands. When rebuilding context it groups repeated commands and errors. The default `--budget` allows 12,000 estimated tokens for text memory at three UTF-8 bytes each. This excludes images, system instructions, turn metadata and model output.

**Compaction** replaces older conversation with a summary. It begins at 80% of the model's context capacity by default, including image tokens.

- With two available sequence slots, a separate text stream summarizes earlier events while the agent keeps acting.
- With one slot, the agent releases the action request before summarizing.

Between turns the agent saves the summary, keeps any intervening events and opens a new context with fresh images.

The gateway reserves 4,096 output tokens for each reply. If an update would overflow the context, it rejects the update before generation. The agent compacts history and observes again. If the first observation already exceeds the limit, the instruction stops. See [gateway setup](gateway.md) for server settings and [development](development.md) for the request traces and timing fields.

## Credits

The [keyboard layout](../native/Client/KeyboardLayout.swift) and [input executor](../native/Client/InputExecutor.swift) adapt code from Freefall. See the [Freefall license](FREEFALL-LICENSE.txt). The [independent research notes](https://github.com/leezhuuuuu/skydive-research/blob/main/docs/02-architecture/model-and-inference.md) inspired the image sizing and memory design.
