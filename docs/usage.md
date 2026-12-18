# Using freedive

[Start with the demo](../README.md#try-the-demo) if this is your first run. To use your desktop, [connect to the agent server](webrtc.md) and check your [Mac permissions](../README.md#2-check-permissions).

[Controls](#steer-a-live-session) · [Privacy](#privacy-and-saved-data) · [Configuration](#configuration) · [Command line](#command-line) · [Troubleshooting](#troubleshooting)

## Steer a live session

Run `make live` from the project folder. The launch window may minimize until you quit. Check the host and model in the panel before sending an instruction. A local address can forward to a remote machine.

Give the agent an outcome you can check. For example, try these requests one at a time.

> Open a new TextEdit document and type a three-item packing list for a rainy day. Leave it unsaved.

> In that same document, put the umbrella first and add a title.

Paste a whole instruction, including line breaks, then press Return or click **Send**. The panel hides while freedive works. Click the field when the panel returns so your next keystrokes go there.

| To… | Do this |
| --- | --- |
| Pause immediately | Move the mouse. Clicking, scrolling or pressing a key such as Escape also pauses control. A click or key can still reach the frontmost app. |
| Continue the same task | Leave the field empty and choose **Resume**. The agent checks the screens again and keeps the remaining time and turns. |
| Correct the task | Pause, then type the correction. The button changes to **Send**. This starts a new instruction with the same history and fresh limits. |
| Respond to a request for help | While paused, handle the blocker yourself. Hide any private material before choosing **Resume**. |
| Follow up | Check the result when **Finished** appears. Send another instruction in the same session. |
| Finish | Pause if needed, then choose **Quit**. Start a new process for an unrelated task. |

Pausing stops capture, clears queued commands and releases held keys and mouse buttons. It cannot undo actions already sent to macOS. A lock, display sleep or user switch also pauses control. **Work can resume automatically when you unlock the Mac.** A manual pause stays in effect until you choose **Resume** or **Send**.

### Preview an instruction

Run `make preview` and type the task in Terminal. A line such as `→ simulated 'open Calculator'` shows a proposed action. The preview simulates the first batch, then waits for another instruction. If the model asks for another look before acting, you may see several turns. A preview cannot verify the eventual result in an app.

In Terminal, type `/stop` to pause, `/resume` to continue or `/quit` to exit. In live mode, use the panel. The terminal running `make live` ignores typed instructions.

Use `make rtc-probe` to test the connection with two synthetic displays and simulated input.

## Privacy and saved data

**Preview and live stream every active, unmirrored display while the agent works.** Close private windows and hide notifications on all monitors. The agent server receives continuous video, including frames between model turns. The model sees selected images, task text, pointer and input state, close-ups and earlier views. Check who operates the server and how they handle requests.

Live control uses your current apps and accounts. The agent can type into a terminal and run commands with that shell’s permissions. The [model instructions](../agent/actions.py) ask for clear authorization before messaging others, spending money or deleting data. There is no separate approval dialog for each action. Supervise the session and verify its results.

The WebRTC client writes turn metrics on the Mac. By default the server keeps task history in memory for the session. The server operator can enable persistent memory and, separately, detailed traces. These files are **unencrypted**.

| Location | When written | Contents |
| --- | --- | --- |
| Mac `.state/metrics.jsonl` | WebRTC client | Task and session IDs, display and input timing, action names, status and token counts |
| Server `DIR/tasks.sqlite` | `FREEDIVE_STATE_DIR=DIR` | Task history, typed strings, notes, summaries and virtual files |
| Server `DIR/runs/` and `DIR/metrics.jsonl` | `FREEDIVE_STATE_DIR=DIR` and `FREEDIVE_TRACE=1` | Per-request screenshots, instructions, model replies and turn metrics |

Git ignores `.state/`. Keep it out of bug reports and shared archives. It may also contain your access token and old [direct-mode runs](development.md#read-a-run). Removing local metrics leaves remote records untouched.

## Configuration

The Mac needs a [loopback WebRTC signaling URL and a token file](webrtc.md). The following exports show the defaults. Keep the token itself out of commands, task text and source control.

```sh
export FREEDIVE_URL=ws://127.0.0.1:8100/rtc
export FREEDIVE_TOKEN_FILE=.state/rtc.token
```

To save settings for Make, create a git-ignored `local.mk` beside the `Makefile`. Only Make reads this file. Its assignments take precedence over shell exports. Direct Python commands use your exported variables or command-line flags.

Run `make live SKYDIVE_TIMEOUT=300` to limit each instruction to five minutes of active work.

By default the server encodes new frames on the GPU while the model generates commands. Use `make live FREEDIVE_VISION=prepare` for background CPU preprocessing or `make live FREEDIVE_VISION=pixels` for on-demand RGB input. See [the measurements and tradeoffs](vision.md).

The embedded WebRTC service gets its model name from vLLM. Only [direct CLI and benchmark runs](gateway.md#configure-the-mac-for-direct-comparisons) use `SKYDIVE_BASE_URL` and `SKYDIVE_MODEL`. If the gateway requires a key for those runs, export `SKYDIVE_API_KEY` or set `SKYDIVE_API_KEY_ENV` to the variable holding the key. The WebRTC token is a separate credential.

## Command line

Run `make setup` once to build the client and Python environment. Run `.venv/bin/python -m rtc.client --help` for all options.

To preview one instruction and exit, redirect standard input from `/dev/null`.

```sh
.venv/bin/python -m rtc.client --task 'Open Calculator.' --turns 5 --timeout 60 </dev/null
```

If the server uses persistent memory, replace the example ID with a previous task ID from that server.

```sh
.venv/bin/python -m rtc.client --execute --task-id 8a3ec2d1f618b729
```

Enter a new instruction. The agent reads saved text memory and looks at the current desktop. It cannot restore old windows or unsaved documents.

| Option | Behavior |
| --- | --- |
| `--url URL`, `--token-file PATH` | Override `FREEDIVE_URL` and `FREEDIVE_TOKEN_FILE`. |
| `--vision MODE` | Select `pixels`, `prepare` or `overlap`. Defaults to `FREEDIVE_VISION` if set, otherwise the server setting. |
| `--execute` | Allow real input. Omitting this flag selects preview. |
| `--fixture` | Use two synthetic displays for a single instruction. Supply `--task` and omit `--execute`. |
| `--task TEXT` | Start immediately with this instruction. In a terminal, the session stays open for follow-ups. |
| `--task-id ID` | Reuse saved text memory and virtual files. Requires `FREEDIVE_STATE_DIR` on the server. |
| `--turns N` | Allow up to 10,000 model turns per instruction by default, including turns with no actions. |
| `--timeout SECONDS` | Override `SKYDIVE_TIMEOUT`. By default there is no overall deadline. The timer excludes pauses. Individual requests still have deadlines. |
| `--plan` | Ask the model for a short text plan before it observes the desktop. |
| `--budget N` | Limit the text history included when rebuilding context. Default 12,000 estimated tokens, minimum 128. |

Without an interactive terminal, supply `--task`. The process runs one instruction, prints the result and exits. A manual pause or request for help returns exit status 2.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `uv`, `swift` or `make` is missing | Follow the [installation links](../README.md#try-the-demo), reopen Terminal and run `uv --version`, `swift --version` and `make --version`. |
| `make doctor` reports `check permission` | Enable the listed permission under **System Settings → Privacy & Security**. Reopen the terminal app if macOS asks. The command exits with an error until all three checks pass. Preview only needs Screen Recording. |
| `0 active` displays or capture is paused | Unlock the Mac, wake the display and run from the active desktop session. Check `make doctor` again. |
| The display layout changed | Check newly connected displays for sensitive content. Restart if you now have more displays than at session start. |
| Missing token, authentication failure or WebRTC connection timeout | Run `make rtc-probe`. Check the [signaling URL, token file and media route](webrtc.md). `make doctor` only checks the Mac. |
| `Persistent inference failed` | Check the [vLLM logs and gateway configuration](gateway.md#troubleshooting). |
| The agent reports success too soon | Inspect the app yourself. Tell the agent what is still missing and how to check it. |
| Time or turn limit reached | Review what changed before sending a new instruction. The agent cannot roll back partial work. |
