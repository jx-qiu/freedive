# Skydive Local

A single visual agent for Apple silicon Macs. Describe a task in the terminal and the model chooses which applications to open, where to click, and what to type. You can change the instruction during a run or follow up after it finishes.

## Start a session

Run these commands from the project folder in a logged-in macOS desktop session. Setup uses Swift 6 Command Line Tools, Git, Make, and uv with Python 3.13. The first build downloads the pinned native client and Python dependencies.

```sh
make doctor
make live
```

1. Check the output of `make doctor`. For local control, enable Screen Recording, Accessibility and Input Monitoring for your terminal or the client listed by macOS in System Settings → Privacy & Security. Reopen the terminal if macOS asks. Confirm that the Screen Recording, Post events and Listen to input checks pass. A microphone is unnecessary.
2. Enter the API key at the hidden prompt. The ignored `local.mk` on this Mac supplies the endpoint and model. Configuration for other checkouts is below.
3. Move the pointer onto the display you want to use. Enter an instruction and press Return. Keep the relevant windows on that display. The native client uses the full display under the pointer when each instruction starts.
4. To steer the agent, return to the terminal, type the correction and press Return. The agent also waits for follow-ups after finishing. Each instruction gets a fresh set of screen observations and keeps the session's memory.

**Both `make live` and `make preview` send full-display images and task text to the configured provider.** Hide sensitive content, including shell history and notifications. `make live` grants the agent control of your real pointer and keyboard for the session. It executes without asking on each action. `make preview` runs one planning turn per instruction with simulated input. `make demo` runs a separate, local AppKit test with a scripted server and no desktop capture.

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
| Physical keyboard or mouse takeover | Pauses the active work when the native input monitor detects intervention. Return to the terminal to continue. |
| `/stop` or double Escape during execution | Stops current work. The terminal remains available. |
| `/resume` | Retries the current instruction with the latest state. |
| `/quit`, Control-D or Control-C | Ends the terminal session. |

Actions already posted to macOS cannot be recalled. The agent shuts down capture between instructions. It never sends a partially received command after an interruption.

## Configuration

Set the following in your shell to override `local.mk` or to use the Python CLI directly. Use a vision-capable model with a streaming Responses API endpoint. The example values are placeholders.

```sh
export SKYDIVE_BASE_URL='https://your-provider.example/v1'
export SKYDIVE_MODEL='your-vision-model'
make setup
.venv/bin/python -m agent --execute --task 'Open TextEdit and write a haiku in a new document.'
```

The endpoint can end in `/v1` or `/responses`. The client requires HTTPS outside loopback. Live requests use macOS curl, TLS verification, no redirects or ambient proxies, a private pipe for the bearer header, and `store: false`. The provider's retention policy still applies.

- Omit `--execute` for preview. Omit `--task` to wait for the first terminal prompt. A noninteractive invocation runs one instruction and needs `--task` and `SKYDIVE_API_KEY`. Keep credentials out of files and command arguments.
- Pass `--task-id ID` with a previously printed session ID to continue with its history and files. Enter a new prompt as usual. A restart preserves text memory and observes the current desktop.
- `--turns` and `--timeout` default to 20 model turns and 180 seconds per instruction. Time waiting for user input is excluded. `--budget` controls the text memory estimate. Run `.venv/bin/python -m agent --help` for details.

## Agent design

- [Session](agent/__main__.py) listens to terminal input while the model streams. A correction cancels the request, closes the native connection and starts the new instruction with the same SQLite memory. A local interruption closes the current connection and drops pending commands.
- [Desktop](agent/desktop.py) connects to a [pinned Freefall client](https://github.com/walidboulanouar/freefall/tree/e369e3ecf6733df6e6de389d2050f487c8f361cf/app) over a private loopback WebSocket. The [patch](native/freefall.patch) increases local capture resolution, checks permission to post input and enables a synthetic test mode. See the [Freefall license](docs/FREEFALL-LICENSE.txt).
- [Vision](agent/vision.py) samples up to 10 frames per second and keeps the latest eight in memory. Every visual request includes the current full screen. The normal image fits within 768 tiles of 32 × 32 pixels. An `inspect` command can request a higher-resolution full screen or add a detail crop of up to 2,048 tiles for one turn. Action coordinates map back through the crop. Provider token counts may differ from tile counts.
- [Planner](agent/loop.py) parses complete [action lines](agent/actions.py) as they arrive. It checks the latest image before dispatch and waits for a native acknowledgment. App switches, clicks and focus changes end the action batch. The next turn uses a fresh observation before typing continues. A final fragment is usable only after successful response completion.
- [Memory](agent/memory.py) pins the latest user goal. At 75% estimated text occupancy or 64 active events, the same model summarizes older events in a text-only call. Up to 16 recent events survive within a quarter of the budget. Virtual files, notes and paged history remain available across windows. The default estimate is 12,000 text tokens at three UTF-8 bytes each, excluding instructions, turn metadata, images and output.
- [Responses](agent/responses.py) starts a fresh request at each observation. The [independent research notes](https://github.com/leezhuuuuu/skydive-research/blob/main/docs/02-architecture/model-and-inference.md) inspired the visual budgets and memory design. The client implements its own scheduling and compaction. It has no access to the server's KV cache or mid-generation image injection.

## Tests and local state

`make test` covers steering during a partial response, takeover, native command boundaries, interruption, compaction, and a 100-step memory test. `make check` also exercises the [AppKit directory](tests/demo.py) and sends dry-run commands to the compiled Swift client using synthetic gray frames. These checks do not drive other apps or transmit desktop screenshots.

`.state/tasks.sqlite` stores unencrypted task text, including typed strings, previous requests and virtual files. `.state/metrics.jsonl` records image dimensions, timing, window index and available provider token counts. Disk history can grow over time. Screenshots stay in memory locally. The state directory, dependencies and machine-specific settings are ignored by Git.
