# Connect a Mac to the agent

The Mac and the [embedded agent](../server/service.py) use one plain WebSocket on TCP port 80. Each Mac opens its own connection. Commands, screenshots and task text travel in cleartext. Anyone who can reach the listener can start a session. Use an isolated, trusted network and keep the model API private.

## Run the agent server

Install the [gateway inside vLLM](gateway.md#add-the-gateway-to-vllm). Use the same freedive revision on both hosts. Before starting vLLM, set `FREEDIVE_HOST` to the server’s internal IP address. The following examples use a placeholder address.

```sh
export FREEDIVE_HOST=192.0.2.10
```

Keep the vLLM API bound to loopback. One API process starts the agent listener when the model is ready. The server account needs permission to bind TCP port 80.

| Server setting | Effect |
| --- | --- |
| `FREEDIVE_HOST` | Bind the agent to this interface. Defaults to `127.0.0.1` for local testing. |
| `FREEDIVE_PORT` | Defaults to 80. For unprivileged local tests, select a free high port and include it in the Mac URL. |
| `FREEDIVE_VISION` | Default [vision mode](vision.md). The client can override it for its session. |
| `FREEDIVE_STATE_DIR` | Save task memory in this directory. Leave unset on a shared server to keep memory local to each connection. Anyone with a task ID can reopen saved tasks. |
| `FREEDIVE_TRACE=1` | Save model images and conversations. Requires `FREEDIVE_STATE_DIR`. See [data retention](usage.md#privacy-and-saved-data). |

## Connect the Mac

Replace the example address with the server’s internal address. Run the following from the project root.

```sh
export FREEDIVE_URL=ws://192.0.2.10
make doctor
```

`make doctor` checks Mac permissions and active displays. It also sends two synthetic color cards through the WebSocket and verifies a simulated click on the second display. The test does not stream your desktop or move your pointer. The server check still runs if a Mac permission is missing. See [troubleshooting](usage.md#troubleshooting) for either kind of failure.

Look for `Ready. Run make live.` in Terminal. Hide private windows and notifications on every display. Run `make live` in the same terminal to [send your first instruction](usage.md#steer-a-live-session). Live mode streams your screens and controls your mouse and keyboard.

## Protocol version

The Mac offers one WebSocket subprotocol, `freedive.vN`. The server accepts only an exact match and otherwise returns HTTP 409 with its required version in `X-Freedive-Protocol`. The client checks the negotiated subprotocol before starting capture. This uses the existing WebSocket handshake.

Only bump [`PROTOCOL_VERSION`](../transport/link.py) when the wire format or the meaning of messages changes. Internal client or server changes keep the same version.

## Wire format

- The Mac opens `ws://HOST/`. The server sends its model name and retention settings before the Mac starts capture. Each text message holds one JSON object.
- Each binary message holds one UTF-8 JSON metadata line, a line feed and an unchanged Annex B H.264 access unit. Metadata identifies the display, capture epoch, sequence, timing and sampled input state. No additional compression is negotiated.
- The [writer](../transport/link.py) prioritizes queued controls, then rotates through displays. A frame already written to TCP cannot be overtaken. Each side buffers up to three frames per display. A gap or overflow drops that display’s queued frames and waits for a keyframe.
- A pause clears video queues and decoders. The next layout establishes a new epoch. A disconnect ends the session and releases held inputs on the Mac.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Connection refused or HTTP 502 | Verify the server address, listener permissions, port availability and WebSocket upgrade support on the route. |
| HTTP 403 | Use the native client. The service rejects browser-originated requests. |
| Older client or HTTP 409 | Run `git pull` and rerun `make doctor`. Clients from before protocol versioning may show only the HTTP error. |
| Older server or unconfirmed protocol | Ask the operator to update the server and check that the route preserves `Sec-WebSocket-Protocol`. |
| The connection closes mid-task | Check server logs and Mac capture. During active control the server stops if any display goes eight seconds without usable video. Inspect the desktop before starting another session. |
| The connection works but inference fails | See [gateway troubleshooting](gateway.md#troubleshooting). |
