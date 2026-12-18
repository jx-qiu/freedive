# freedive

**A fast, open-source computer-use agent for macOS.** Describe a task and freedive opens apps, clicks and types for you.

## Quickstart

**1. Check your setup.** From the project folder on your [Mac](#prerequisites), run the following with your [server address](docs/websocket.md#connect-the-mac). Skip the export for localhost.

```sh
export FREEDIVE_URL=ws://192.0.2.10
make doctor
```

`make doctor` installs dependencies, builds the client and checks Mac permissions. It tests the model with two synthetic displays and a simulated click. Your desktop stays private.

If needed, enable **Screen Recording**, **Accessibility** and **Input Monitoring** under **System Settings → Privacy & Security** for the app macOS identifies. Rerun `make doctor` and look for `Ready. Run make live.`

**2. Start freedive** in the same terminal. Hide private windows and notifications first. Live mode streams **all active displays** and lets the agent control your Mac. Use a trusted network because the WebSocket is unencrypted and unauthenticated.

```sh
make live
```

Type a task in the panel and choose **Send**.

> Open Calculator and multiply 27 by 43. Put the equation and result in a new TextEdit document. Leave it open without saving.

**Move the mouse to pause.** Choose **Resume** to continue or **Quit** to end the session.

## Prerequisites

- Apple silicon Mac running macOS 14 or later.
- Swift 6 and Make. Run `xcode-select --install` to install Apple’s Command Line Tools.
- [uv](https://docs.astral.sh/uv/getting-started/installation/). With Homebrew, run `brew install uv`.
- A running [freedive server](docs/gateway.md). The default port is 80.

[Usage and troubleshooting](docs/usage.md) · [How it works](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [All docs](docs/README.md)

## License

freedive is available under the [MIT License](LICENSE). The native input code includes work from Freefall under its [original MIT notice](docs/FREEFALL-LICENSE.txt).
