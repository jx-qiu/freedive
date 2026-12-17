# Connect a model server

The [WebRTC agent server](webrtc.md) sends selected images to the [freedive gateway](../gateway/skydive_gateway.py) inside vLLM. The gateway keeps the conversation open between actions. Set up the gateway on the same host as the agent server. [The demo](../README.md#try-the-demo) works without it.

- **Someone else runs the agent server.** Follow the [WebRTC client setup](webrtc.md#connect-the-mac). The Mac needs the agent token and a route for media.
- **You run the server.** Start with a working vLLM deployment and [add the gateway](#add-the-gateway-to-vllm). Building the Mac client does not install vLLM or download model weights.

## Configure the Mac

This section is for benchmarks and direct comparison runs with `python -m agent`. For `make live` and `make preview`, configure the vLLM URL on the agent server instead. You can also run the probe below on that host and skip the port 8000 tunnel.

### 1. Make the gateway reachable on loopback

The client accepts `127.0.0.1`, `localhost` or another loopback address. If the server already listens locally, skip the tunnel.

For a remote server, open a separate Terminal window on the Mac. Replace `user@model-host` with your SSH destination. This example forwards port 8000 on the Mac to port 8000 on the server.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8000:127.0.0.1:8000 user@model-host
```

Leave this window open while you work. A successful tunnel can look idle. Press Control-C in that window when finished. **A tunnel still sends your screens and instructions to the remote machine.**

### 2. Set the address and model

In your main Terminal window, open the project folder and run the following. Change the port and model name to match your setup.

```sh
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
make setup
```

Use the name vLLM serves, which can differ from the model directory. If the server requires a key, [configure authentication](usage.md#configuration) in the same shell.

The client turns `http://127.0.0.1:8000/v1` into `ws://127.0.0.1:8000/v1/skydive`. You can supply the WebSocket URL directly. An old address ending in `/v1/responses` also resolves to the WebSocket route. An HTTP API alone cannot handle the session.

### 3. Test without sharing your desktop

If the server has at least two sequence slots, run the [gateway test](../tests/session_probe.py). It sends generated color cards and text to the model. It checks that the model remembers a previous card, can reuse an unchanged image and retains a note while summarizing earlier turns.

```sh
.venv/bin/python -m tests.session_probe
```

Look for `Native multimodal continuation and compaction passed.` The test reads shell exports, so settings saved only in `local.mk` won’t reach it. With one slot, skip this test and use preview when you are ready to share your screens.

Next, [check permissions and preview your first task](../README.md#2-check-permissions).

## Add the gateway to vLLM

**Run these steps on the model server.** The gateway uses private APIs in vLLM **0.35.0** and the DeepSeek turn format. The tested model is [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). Changing the model name alone does not adapt the gateway to another chat template.

1. Keep a copy of your working launcher. Copy the entire [`gateway/` package](../gateway/) from the same revision as the agent to the server.
2. Add the following exports **before** `vllm serve` in the new launcher. Replace `/path/to/freedive` with the absolute path of the directory containing `gateway/`.

   ```sh
   export VLLM_USE_RUST_FRONTEND=0
   export PYTHONPATH="/path/to/freedive${PYTHONPATH:+:$PYTHONPATH}"
   ```

3. Add `--middleware gateway.skydive_gateway.Gateway --enable-mm-embeds` to your existing `vllm serve` command. Keep the model path and worker parallelism. Use one API frontend process because the image connections share its in-memory cache. Bind to `127.0.0.1` and restrict access to trusted clients. The [GPU encoder](vision.md) requires embedding support and a local checkpoint. The two CPU modes work without the embedding flag.
4. Check capacity using the table below. Restart the server with the new launcher when it is idle, then [test the connection](#3-test-without-sharing-your-desktop) and [start the agent server](webrtc.md).

| Setting | What to allow |
| --- | --- |
| Image count | One image per active display plus up to two extra images for a close-up and a recalled view. For two displays, allow at least four images. |
| Context length | Room for instructions, text and image tokens plus 4,096 tokens reserved for the reply. |
| Sequence slots | Two or more allow summarization during a task. One slot works for normal sessions with a pause for summarization. |
| Idle timeout | The gateway waits 24 hours between updates by default. Set `SKYDIVE_GATEWAY_IDLE_SECONDS` to a positive integer on the server to change it. Idle sessions can occupy a slot and GPU memory. |

The middleware sets `temperature=1.0`, `top_p=1.0`, disables reasoning and caps each reply at 4,096 tokens. This applies to actions, plans and summaries. Restart the server after updating the middleware. To roll back, restore the previous launcher and restart. Clients that require `/v1/skydive` will then lose access.

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| The URL is rejected | Use a loopback host with a `/v1` or `/v1/skydive` path. Keep credentials, query strings and fragments out of the URL. |
| The tunnel says the address is in use | Pick a different local port. For example, forward `127.0.0.1:8001:127.0.0.1:8000` and change the client URL to port 8001. |
| `Persistent inference failed` | Verify the tunnel is open, the served name matches and the gateway was loaded. Check the vLLM log for the WebSocket connection. A successful HTTP request alone does not test this route. |
| The first reply succeeds but the second fails | Check the vLLM version and DeepSeek chat template. The gateway checks the turn separator on later requests. |
| `Initial observation exceeds the model context` | Increase server context capacity or reduce the number of active displays. |
| Only multi-display tasks fail | Update older gateway copies that cap requests at three images. Check the model server’s image limit and restart after changes. |
| The connection expired during a pause | Resume or send a new instruction. The client can rebuild context from text memory and current screens. After a failure during execution, check the desktop before retrying. |

See [how sessions work](architecture.md#how-long-tasks-fit-in-memory) for the details of summarization and recovery.
