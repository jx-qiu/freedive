# Connect a Mac to the WebRTC agent

Run the Python agent on the host with the [vLLM gateway](gateway.md#add-the-gateway-to-vllm). The Mac needs Swift, Python, a token for this service, and a route to the server. It never needs the model's API key. See [how the pipeline works](architecture.md) and [what data leaves your Mac](usage.md#privacy-and-saved-data).

## Run the agent server

Use the same checkout on both machines. In the server checkout, install the Python packages in their own environment, separate from vLLM. Use a private directory and generate the access token **once**.

```sh
umask 077
mkdir -p .state
test -s .state/rtc.token || openssl rand -hex 32 >.state/rtc.token
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
make rtc-server
```

This starts a loopback listener on port 8100. Make creates `.venv` with uv and installs the pinned dependencies there. With an existing dedicated environment, use `uv pip install --python /path/to/venv/bin/python -r requirements.txt` and `/path/to/venv/bin/python -m server`. Run `python -m server --help` in that environment for all flags. Set any model key on the server only.

By default the agent keeps task history in session memory. To save text memory between sessions, add `--state-dir .state` to the Python command. Adding `--trace` also saves screenshots and model exchanges. The token grants access to this service and its task store. Use a separate server, token and state directory per trusted user.

The server defaults to `--vision overlap` for concurrent GPU encoding. Each client may select a [vision mode](vision.md) at session start. Keep the agent and gateway on the same host so binary RGB traffic stays on loopback. Run `make rtc-motion` on the Mac to test the default path on a changing synthetic display, or `make rtc-motion FREEDIVE_VISION=prepare` to test CPU preprocessing.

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

3. Run `make rtc-probe`. The Mac streams two synthetic color cards and simulates the commands locally. The [probe](../tests/rtc_probe.py) checks the receipts for exactly one click at `400 300` on display 2, allows pointer movement and reports whether post-click video arrived. Check the model's color report for red then blue. A failed input check can mean the model chose the wrong action even if transport worked. The deterministic counterpart is [the scripted integration test](../tests/test_rtc_session.py).

4. Check [Mac permissions](../README.md#2-check-permissions) and hide private information on every display. `make preview` streams your desktop and prints proposed actions. `make live` enables foreground control.

## Use a TURN relay over SSH

Use this layout when only an SSH route into the model host is available. Run coturn on the agent host and bind the TCP listener to loopback. The Mac connects through SSH and the relay reaches the server's WebRTC socket over UDP on the same host. Each authenticated session gets temporary TURN credentials.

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

2. Run `turnserver -c "$PWD/.state/turn.conf"`. Start the agent in another shell with the same model configuration. The URI is the relay address **as seen from the Mac**.

   ```sh
   .venv/bin/python -m server --turn 'turn:127.0.0.1:3478?transport=tcp' \
     --turn-key-file .state/turn-key
   ```

3. On the Mac, use one tunnel for both ports. Close any earlier signaling-only forward first. The SSH port defaults to 22. To reuse your settings, put `FREEDIVE_SSH = user@host` and `FREEDIVE_SSH_PORT = 22` in the git-ignored `local.mk` and run `make rtc-tunnel`. Keep passwords out of that file.

   ```sh
   make rtc-tunnel FREEDIVE_SSH=user@host FREEDIVE_SSH_PORT=22
   ```

   Keep the tunnel open and run `make rtc-probe` from another terminal. No Mac forward for vLLM port 8000 is needed.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Connection refused | Verify the agent process and the SSH forward for port 8100. |
| HTTP 401 | Check the agent token file on both sides. Browser-origin requests are rejected. |
| Negotiation times out after credentials work | Check direct UDP connectivity or the TCP forward for port 3478, coturn credentials, peer allowlist and the host IP. |
| Video stops mid-task | Check the server, relay and Mac capture. Loss of media, signaling or control ends the session. Inspect the desktop before restarting. Inputs are never automatically replayed. |
| The desktop now has more displays | Start a new session to negotiate the additional tracks. A resume can reuse up to the original number of tracks. |
| Slow or incomplete actions | Inspect the [timing and receipt fields](development.md#find-the-source-of-a-delay). Capture and input times share the Mac clock. Use the per-action differences for end-to-end latency. |
