# freedive

**A fast, open-source computer-use agent for macOS.**

Tell freedive what you want to do in plain language. It looks at your screens, opens apps, clicks and types. You can interrupt it mid-task, correct an instruction or ask a follow-up.

During a task, your Mac streams each display over WebRTC. The server [prepares new frames while the model writes commands](docs/vision.md) and sends back each command as it arrives. Your Mac can act on the first command while the model is still writing the next one.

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

| Command | Displays sent to the server | What happens on your Mac |
| --- | --- | --- |
| `make demo` | None | A local script searches the sample directory |
| `make rtc-probe` | Two synthetic displays | Test the WebRTC connection and model without sharing your desktop |
| `make rtc-motion` | One changing synthetic display | Verify concurrent GPU encoding and the next observation after a simulated click |
| `make preview` | All active displays | Terminal shows the first proposed actions |
| `make live` | All active displays | The agent uses your real mouse and keyboard |

**Before preview or live use**, hide private windows and notifications on every display. Both modes send video, instructions and input state to the agent server, which may be remote. Check the server’s [data retention settings](docs/usage.md#privacy-and-saved-data).

### 1. Connect to the agent server

The agent runs inside the vLLM API process. Follow the [WebRTC setup](docs/webrtc.md) to enable it, or get the signaling URL and token file from your server operator. The Mac uses a loopback URL (default `ws://127.0.0.1:8100/rtc`) and requires a matching token in `.state/rtc.token`. [Override these settings](docs/usage.md#configuration) if needed.

Test the connection from the Mac first.

```sh
make rtc-probe
```

This sends two color cards through the video and inference path. If the peers cannot connect directly, configure a [TURN relay](docs/webrtc.md#use-a-turn-relay-over-ssh) in addition to the signaling tunnel. Both [benchmark runners](docs/benchmarks.md) use the same WebRTC connection. Start with offscreen WebKit to test a graded task without sharing your desktop.

### 2. Check permissions

```sh
make doctor
```

In **System Settings → Privacy & Security**, enable permissions for the terminal app or client macOS identifies. The build still calls the client `SkydiveClient`.

- **Preview** needs only **Screen Recording**. You can proceed if the other two checks fail.
- **Live** also needs **Accessibility** and **Input Monitoring**. Run `make doctor` again and look for three `OK` results and at least one active display.

If you restart Terminal, reopen the project folder and restore any custom connection settings.

### 3. Preview a task

```sh
make preview
```

With Calculator closed, enter `Open Calculator.` at the prompt. Look for a `simulated` line. Calculator should stay closed. Type `/quit` to return to the shell.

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
