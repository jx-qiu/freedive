# How freedive works

The model chooses actions from screenshots. Python checks each command and keeps the task history. The Mac client captures displays and posts input.

A **turn** pairs a desktop observation with one model reply. A **session** can span many turns and multiple user instructions.

To follow one turn without sharing your screen, run `make demo`. In the [scripted search](../tests/demo_server.py), the agent types `Jev`, clicks Search and checks the results on a later turn. The [demo](../tests/demo.py) uses the same Python loop as live mode, with a local test window and scripted replies in place of the desktop and model server.

## Follow a live instruction

### 1. Read the goal

[The session controller](../agent/__main__.py) receives an instruction from the [Mac panel](../native/Client/InstructionPanel.swift) over a private pipe. The panel hides before the agent starts work. [The agent loop](../agent/loop.py) normally asks the model for actions on the first observation. With `--plan`, it first requests a short text plan. Only the action stream can drive the desktop.

### 2. Capture the desktop

[ScreenCaptureKit](../native/Client/Capture.swift) keeps the latest frame of each active, unmirrored display at up to 30 frames per second. At the start of a turn, [the Python client](../agent/desktop.py) requests those frames over a pipe. The model gets one snapshot per turn, even while capture continues.

The [Swift renderer](../native/Client/ImageRenderer.swift) uses Core Image with Metal when available. It encodes a JPEG for the model and makes a 128 × 80 grayscale thumbnail for change detection. Python forwards the desktop JPEGs without decoding them.

| View | Size limit | Purpose |
| --- | --- | --- |
| Source frame | 2,560 pixels on the long edge | Map coordinates and sample close-ups |
| Each display | 1,536 tiles of 32 × 32 pixels | Show the entire display, main display first |
| Optional close-up | 2,048 additional tiles | Show a detailed region for the next turn |

Each display has its own size allowance. The renderer counts tiles to decide how much to resize an image. The model counts visual tokens separately.

### 3. Send the observation

The [inference client](../agent/persistent.py) opens a WebSocket to the [gateway](../gateway/skydive_gateway.py). The gateway keeps a single vLLM request open across turns. It appends new observations between replies through vLLM's `StreamingInput`.

The first turn includes the operating instructions, current goal, text history, numbered images and display sizes. Later turns add new events and images. They repeat display sizes when the display count or dimensions change. The model sees the measured cursor when available, plus any held inputs, pending commands and input failures.

If an image's number, display, crop, dimensions and JPEG bytes all match the previous turn, Python sends an “unchanged” label. It sends full images after a pause, at the start of a new context and for explicitly recalled views.

### 4. Act while the reply is arriving

The model can send up to six [action lines](actions.md) per reply. The [parser](../agent/actions.py) checks each line as it arrives. If a final line lacks a newline, the agent waits for the gateway to confirm success before using it. A connection failure stops the instruction without replaying earlier inputs.

For a click, [Python](../agent/vision.py) converts the model's image coordinates into capture pixels. [Swift](../native/Client/Display.swift) uses the display's scale and origin to convert those pixels into global macOS coordinates. The [input executor](../native/Client/InputExecutor.swift) posts tagged Quartz events in order. For typing, it uses the current keyboard layout with a Unicode fallback.

Python waits for an acknowledgment once 12 commands are outstanding. The next observation can arrive while earlier actions are still running. Even after the executor acknowledges a click, the app may take time to redraw or ignore the click entirely.

### 5. Check the result

The model can request another observation, send more actions, ask for help with `stop`, or report success with `done`. On `done`, the agent waits for outstanding inputs to finish and returns the model's answer without another screenshot or independent review. In the search example, the model should check the results heading before claiming success.

## What happens on interruption?

The [event tap](../native/Client/Takeover.swift) recognizes the agent's tagged events and pauses live control on physical input. A [desktop lock](../native/Client/DesktopAccess.swift) also suspends capture and execution. The [native client](../native/Client/Client.swift) clears the queue and releases held keys and buttons. It cannot take back events already posted to macOS.

The WebSocket reader lets any reply finish while discarding unsent commands. On resume, Python checks the connection and sends recent dispatch records, an interruption notice and fresh images. If the connection expired, Python rebuilds context from saved text and the current screen. See [session controls](usage.md) for how to resume or change the instruction.

## How long tasks fit in memory

The agent keeps three kinds of history with different lifetimes.

| History | What it keeps | When it changes |
| --- | --- | --- |
| Model context | The conversation and images in the active vLLM request | A new context starts after compaction or recovery from a lost connection. |
| [Visual history](../agent/vision.py) | Up to four earlier views in process memory | On a substantial scene change, the agent saves the previous view of the display that changed most. |
| [Task memory](../agent/memory.py) | The goal, prior requests, actions, notes, virtual files and summaries in SQLite | Each new instruction becomes the current goal. A later process can reopen this history with `--task-id`. |

Within one context, Python sends retrieved text and feedback without repeating the model's own commands. When rebuilding context it groups repeated commands and errors. The default `--budget` allows 12,000 estimated tokens for text memory at three UTF-8 bytes each. This excludes images, system instructions, turn metadata and model output.

**Compaction** replaces older conversation with a summary. It begins at 80% of the model's context capacity by default (`--watermark 0.80`), including image tokens.

- With two available sequence slots, a separate text stream summarizes earlier events while the agent keeps acting.
- With one slot, the agent releases the action request before summarizing.

Between turns the agent saves the summary, keeps any intervening events and opens a new context with fresh images.

The gateway reserves 4,096 output tokens for each reply. If an update would overflow the context, it rejects the update before generation. The agent compacts history and observes again. If the first observation already exceeds the limit, the instruction stops. See [gateway setup](gateway.md) for server settings and [development](development.md) for the request traces and timing fields.

## Credits

The [keyboard layout](../native/Client/KeyboardLayout.swift) and [input executor](../native/Client/InputExecutor.swift) adapt code from Freefall. See the [Freefall license](FREEFALL-LICENSE.txt). The [independent research notes](https://github.com/leezhuuuuu/skydive-research/blob/main/docs/02-architecture/model-and-inference.md) inspired the image sizing and memory design.
