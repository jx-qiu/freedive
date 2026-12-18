# Connect a Mac to the WebRTC agent

The [WebRTC service](../server/service.py) and agent run in the vLLM API process. The Mac needs Swift, Python, a token for this service and a route to the server. It never needs the model's API key. See [how the pipeline works](architecture.md) and [what data leaves your Mac](usage.md#privacy-and-saved-data).

## Run the agent server

Use the same checkout on both machines. On the model host, open the project directory and generate the access token **once** in a private directory.

```sh
umask 077
mkdir -p .state
test -s .state/rtc.token || openssl rand -hex 32 >.state/rtc.token
chmod 600 .state/rtc.token
export FREEDIVE_TOKEN_FILE="$PWD/.state/rtc.token"
```

Set `FREEDIVE_TOKEN_FILE` to this absolute path in the environment that runs `vllm serve`. [Install the WebRTC dependencies and configure the gateway](gateway.md#add-the-gateway-to-vllm) in the same vLLM environment. The middleware starts the signaling listener on `127.0.0.1:8100` and reads the model name from the engine. Without a token file setting, WebRTC stays disabled.

Set any optional variables below **before launching vLLM**. The token grants access to the service and its task store. Use a separate server, token and state directory per trusted user.

| Server variable | Effect |
| --- | --- |
| `FREEDIVE_PORT` | Change the signaling port from 8100. Update the SSH forward accordingly. |
| `FREEDIVE_VISION` | Set the default [vision mode](vision.md). The default is `overlap` for concurrent GPU encoding. A client can override it at session start. |
| `FREEDIVE_TURN` and `FREEDIVE_TURN_KEY_FILE` | Configure a [TURN relay](#use-a-turn-relay-over-ssh) if direct UDP connectivity is unavailable. |
| `FREEDIVE_STATE_DIR` | Save text memory between sessions in a private directory. The default keeps it in memory for one session. |
| `FREEDIVE_TRACE=1` | Save screenshots and model exchanges. Requires `FREEDIVE_STATE_DIR`. See [data retention](usage.md#privacy-and-saved-data). |

## Connect the Mac

1. Use a trusted channel to copy the agent token into a private file. For example, replace the host and checkout path below. Keep the TURN secret on the server.

   ```sh
   umask 077
   mkdir -p .state
   scp user@host:/path/to/freedive/.state/rtc.token .state/rtc.token
   chmod 600 .state/rtc.token
   make setup
   ```

2. Forward signaling with SSH. With direct UDP connectivity between peers, run the following in another terminal and keep it open.

   ```sh
   ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8100:127.0.0.1:8100 user@host
   ```

   SSH forwards TCP. When the server is behind a firewall that blocks WebRTC media, use the [relay setup](#use-a-turn-relay-over-ssh) below. If both processes run on one machine, skip SSH.

3. Run `make rtc-probe`. The Mac streams two synthetic color cards and simulates the commands locally. The [probe](../tests/rtc_probe.py) checks the receipts for exactly one click at `400 300` on display 2, allows pointer movement and reports whether post-click video arrived. Check the model's color report for red then blue. Run `make rtc-motion` to [verify the vision pipeline](vision.md#verify-the-path) with a card that changes color after the click.

4. Check [Mac permissions](../README.md#2-check-permissions) and hide private information on every display. `make preview` streams your desktop and prints proposed actions. `make live` enables foreground control.

## Use a TURN relay over SSH

Use this layout when only an SSH route into the model host is available. Run coturn on the agent host and bind the TCP listener to loopback. The Mac connects through SSH and the relay reaches the server's WebRTC socket over UDP on the same host. Each authenticated session gets temporary TURN credentials.

For TURN over TCP, the Mac spaces out large video packets to reduce loss when the relay forwards an entire keyframe over UDP. The shared video transport can send 32 kB immediately and up to 8 MB/s after that. Input and control messages travel on the data channel and bypass this pacing. The client uses a private aiortc 1.17.2 send method, so check this path when upgrading aiortc.

1. Install coturn on the server. Create a **separate** private shared secret with `umask 077` and `openssl rand -hex 32 >.state/turn-key`. Create a private `.state/turn.conf` with these settings. Replace both instances of `HOST_IP` with the same local, non-loopback IPv4 address advertised by the agent's ICE candidates. Replace `SHARED_SECRET` with the contents of `.state/turn-key`. The allowlist keeps relay traffic on the agent host.

   ```ini
   listening-ip=127.0.0.1
   listening-port=3478
   relay-ip=HOST_IP
   no-udp
   no-tls
   no-dtls
   no-cli
   no-multicast-peers
   no-tcp-relay
   realm=freedive
   use-auth-secret
   static-auth-secret=SHARED_SECRET
   denied-peer-ip=0.0.0.0-255.255.255.255
   denied-peer-ip=::-ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff
   allowed-peer-ip=HOST_IP
   total-quota=8
   ```

2. Run `turnserver -c "$PWD/.state/turn.conf"`. In the vLLM launcher, set the relay address **as seen from the Mac** and the absolute path to the shared secret before starting the model.

   ```sh
   export FREEDIVE_TURN='turn:127.0.0.1:3478?transport=tcp'
   export FREEDIVE_TURN_KEY_FILE=/path/to/freedive/.state/turn-key
   ```

3. On the Mac, use one tunnel for both ports. Close any earlier signaling-only forward first. The SSH port defaults to 22. To reuse your settings, put `FREEDIVE_SSH = user@host` and `FREEDIVE_SSH_PORT = 22` in the git-ignored `local.mk` and run `make rtc-tunnel`. Keep passwords out of that file.

   ```sh
   make rtc-tunnel FREEDIVE_SSH=user@host FREEDIVE_SSH_PORT=22
   ```

   Keep the tunnel open and run `make rtc-probe` from another terminal. No Mac forward for vLLM port 8000 is needed.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Connection refused | Check that the vLLM launcher sets `FREEDIVE_TOKEN_FILE`, the API process started the WebRTC listener and SSH forwards port 8100. |
| HTTP 401 | Check the agent token file on both sides. Browser-origin requests are rejected. |
| Negotiation times out after credentials work | Check direct UDP connectivity or the TCP forward for port 3478, coturn credentials, peer allowlist and the host IP. |
| Video stops mid-task | Check the server, relay and Mac capture. Loss of media, signaling or control ends the session. Inspect the desktop before restarting. Inputs are never automatically replayed. |
| The desktop now has more displays | Start a new session to negotiate the additional tracks. A resume can reuse up to the original number of tracks. |
| Slow or incomplete actions | Inspect the [timing and receipt fields](development.md#find-the-source-of-a-delay). Capture and input times share the Mac clock. Use the per-action differences for end-to-end latency. |
