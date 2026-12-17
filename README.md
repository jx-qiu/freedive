# freedive

**A fast, open-source computer-use agent for macOS.**

Tell freedive what you want to do in plain language. It looks at your screens, opens apps, clicks and types. You can interrupt it mid-task, correct an instruction or ask a follow-up.

freedive can act on the first command while the model is still writing the next one. It skips uploading screenshots that haven’t changed.

[Try the demo](#try-the-demo) · [Use your own desktop](#use-your-own-desktop) · [How it works](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [All docs](docs/README.md)

## Try the demo

You’ll need an Apple silicon Mac running macOS 14 or later, Swift 6, Make and uv.

<details>
<summary>Set up the tools and open the project in Terminal</summary>

1. Run `xcode-select --install` to get Swift and Make through [Apple’s Command Line Tools](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools/). Skip this if you already have them.
2. If you use Homebrew, run `brew install uv`. Otherwise, follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).
3. Download and unzip the source or clone the repository. In Terminal, type `cd` followed by a space, drag the project folder into the window and press Return. Run `ls` and look for `Makefile`.

</details>

From the project folder, run the demo.

```sh
make demo
```

On the first run, uv sets up Python 3.13 and downloads dependencies. A scripted demo opens a sample team directory, searches for **Jev** and closes the window. It needs no model server or desktop permissions. Look for this line in Terminal.

```text
Directory readback · 'Results for Jev'
```

<details>
<summary>See the demo result</summary>

![The sample directory shows one match for Jev, Jev Chen in Engineering](docs/verified-search.jpg)

</details>

## Use your own desktop

| Command | Screens shared with a model | What happens on your Mac |
| --- | --- | --- |
| `make demo` | None | A local script searches the sample directory |
| `make preview` | All active displays | Terminal shows the first proposed actions |
| `make live` | All active displays | The agent uses your real mouse and keyboard |

**Before preview or live use**, hide private windows and notifications on every display. Both modes send screenshots, instructions and input state to your model server, which may be remote. They also save unencrypted screenshots and conversations in [`.state/`](docs/usage.md#privacy-and-saved-data).

### 1. Connect a model

You need a vLLM server running the [freedive gateway](docs/gateway.md). A standard API key or a stock vLLM server alone won’t work. If you already have the gateway running or forwarded to port 8000 on your Mac, set the following in the same Terminal window. Use your server’s model name.

```sh
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
```

The `SKYDIVE_*` names remain for compatibility. See [authentication and saved settings](docs/usage.md#configuration) if your server requires a key.

### 2. Check permissions

```sh
make doctor
```

In **System Settings → Privacy & Security**, enable permissions for the terminal app or client macOS identifies. The build still calls the client `SkydiveClient`.

- **Preview** needs only **Screen Recording**. You can proceed if the other two checks fail.
- **Live** also needs **Accessibility** and **Input Monitoring**. Run `make doctor` again and look for three `OK` results and at least one active display.

If you restart Terminal, reopen the project folder and repeat the exports in step 1.

### 3. Preview a task

```sh
make preview
```

With Calculator closed, enter `Open Calculator.` at the prompt. Look for a `dry run` line. Calculator should stay closed. Type `/quit` to return to the shell.

### 4. Go live

**Move the mouse to pause.** Live mode can edit files and run commands without asking you to approve each action. Stay nearby and watch the screen.

```sh
make live
```

Paste this task into the panel and choose **Send**.

> Open Calculator and multiply 27 by 43. Put the equation and result in a new TextEdit document. Leave it open without saving.

Leave the mouse and keyboard alone while freedive works. When the panel returns, check that the new document shows **27 × 43 = 1161**.

Choose **Resume** after a pause, **Send** to give a new instruction or **Quit** to end the session. [Using freedive](docs/usage.md) covers follow-ups, time limits and troubleshooting.

## License

freedive is available under the [MIT License](LICENSE). The native input code includes work from Freefall under its [original MIT notice](docs/FREEFALL-LICENSE.txt).
