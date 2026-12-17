# Using freedive

[Start with the demo](../README.md#try-the-demo) if this is your first run. To use your desktop, [connect a model](gateway.md) and check your [Mac permissions](../README.md#2-check-permissions).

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

Run `make preview` and type the task in Terminal. A line such as `→ dry run 'open Calculator'` shows a proposed action. The preview simulates the first batch, then waits for another instruction. If the model asks for another look before acting, you may see several turns. A preview cannot verify the eventual result in an app.

In Terminal, type `/stop` to pause, `/resume` to continue or `/quit` to exit. In live mode, use the panel. The terminal running `make live` ignores typed instructions.

## Privacy and saved data

**Preview and live both capture every active, unmirrored display.** Close private windows and hide notifications on all monitors. The model can see task text, screenshots, pointer and input state, close-ups and earlier views. If you forward a port, that data reaches the remote server. Check who operates it and how they handle requests.

Live control uses your current apps and accounts. The agent can type into a terminal and run commands with that shell’s permissions. The [model instructions](../agent/actions.py) ask for clear authorization before messaging others, spending money or deleting data. There is no separate approval dialog for each action. Supervise the session and verify its results.

freedive keeps these **unencrypted** files in the project folder until you remove them. Even a failed connection can leave a screenshot on disk.

| Location | Contents |
| --- | --- |
| `.state/runs/` | Screenshots, instructions, model replies and text sent with each request |
| `.state/tasks.sqlite` | Task history, typed strings, notes, summaries and the agent’s virtual files |
| `.state/metrics.jsonl` | Session and task IDs, action names, timing and status for each turn |

Git ignores `.state/`. Keep it out of bug reports and shared archives. To clear all local history, quit every session, then move `.state/` to the Trash. This also removes the memory used by `--task-id`. Removing just a run folder leaves text in the database. Local cleanup has no effect on records held by your server.

## Configuration

For one Terminal session, use the [shell exports in the quickstart](../README.md#1-connect-a-model). To save settings for `make preview` and `make live`, create a file named `local.mk` beside the `Makefile`. Git ignores it.

```make
SKYDIVE_BASE_URL = http://127.0.0.1:8000/v1
SKYDIVE_MODEL = DeepSeek-V4.1-Flash-1214
SKYDIVE_TIMEOUT = 900
```

The timeout is optional. This example allows 15 minutes of active work per instruction. For a single run, override a saved value with `make live SKYDIVE_TIMEOUT=300`.

**Authentication is optional.** If your server requires a key, export it as `SKYDIVE_API_KEY` before starting freedive. If another variable already holds it, add only that variable’s name to `local.mk`.

```make
SKYDIVE_API_KEY_ENV = MY_MODEL_KEY
```

The client sends a bearer token only when the selected variable has a value. It never prompts for a key. Keep the value out of `local.mk`, commands visible on screen and task text.

**Only Make reads `local.mk`.** Its assignments take precedence over shell exports. Direct Python commands, probes and benchmark runners use your exported variables or command-line flags. For the alternate key example, use `export SKYDIVE_API_KEY_ENV=MY_MODEL_KEY` in your shell.

## Command line

Run `make setup` once to build the client and Python environment. Run `.venv/bin/python -m agent --help` for all options. The following examples assume you exported the [connection settings](gateway.md#configure-the-mac).

To preview one instruction and exit, redirect standard input from `/dev/null`.

```sh
.venv/bin/python -m agent --task 'Open Calculator.' --turns 5 --timeout 60 </dev/null
```

To continue a previous task in the live panel, replace the example ID with the one shown in your panel or terminal.

```sh
.venv/bin/python -m agent --execute --task-id 8a3ec2d1f618b729
```

Enter a new instruction. The agent reads saved text memory and looks at the current desktop. It starts a new [run directory](development.md#read-a-run) and cannot restore old windows or unsaved documents.

| Option | Behavior |
| --- | --- |
| `--base-url`, `--model` | Override `SKYDIVE_BASE_URL` and `SKYDIVE_MODEL`. Both settings are required. |
| `--api-key-env NAME` | Read the key from this environment variable. |
| `--execute` | Allow real input. Omitting this flag selects preview. |
| `--task TEXT` | Start immediately with this instruction. In a terminal, the session stays open for follow-ups. |
| `--task-id ID` | Reuse saved text memory and virtual files. |
| `--turns N` | Allow up to 10,000 model turns per instruction by default, including turns with no actions. |
| `--timeout SECONDS` | Override `SKYDIVE_TIMEOUT`. By default there is no overall deadline. The timer excludes pauses. Individual requests still have deadlines. |
| `--plan` | Ask the model for a short text plan before it observes the desktop. |
| `--budget N` | Limit the text history included when rebuilding context. Default 12,000 estimated tokens, minimum 128. |
| `--watermark FRACTION` | Start [summarizing history](architecture.md#how-long-tasks-fit-in-memory) at this fraction of model capacity. Default 0.80, strictly between 0 and 1. |

Without an interactive terminal, supply `--task`. The process runs one instruction, prints the result and exits. A manual pause or request for help returns exit status 2. In live mode a result card appears for up to eight seconds.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `uv`, `swift` or `make` is missing | Follow the [installation links](../README.md#try-the-demo), reopen Terminal and run `uv --version`, `swift --version` and `make --version`. |
| `make doctor` reports `check permission` | Enable the listed permission under **System Settings → Privacy & Security**. Reopen the terminal app if macOS asks. The command exits with an error until all three checks pass. Preview only needs Screen Recording. |
| `0 active` displays or capture is paused | Unlock the Mac, wake the display and run from the active desktop session. Check `make doctor` again. |
| The display layout changed | Check all newly connected displays for sensitive content, then resume to capture the new layout. |
| The model or URL is missing or wrong | Check whether `local.mk` overrides shell settings. Direct Python commands need exported values or flags. |
| `Persistent inference failed` or connection timeout | Check the [gateway and tunnel](gateway.md#troubleshooting). `make doctor` only checks the Mac. |
| The agent reports success too soon | Inspect the app yourself. Tell the agent what is still missing and how to check it. |
| Time or turn limit reached | Review what changed before sending a new instruction. The agent cannot roll back partial work. |
