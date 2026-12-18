# Connect a model server

The [freedive gateway](../gateway/skydive_gateway.py) hosts the [WebRTC service](webrtc.md) and agent in the vLLM API process. The [embedded adapter](../gateway/embedded.py) passes selected images to the model in memory and keeps the conversation open between actions. [The demo](../README.md#try-the-demo) works without a model server.

- **Someone else runs the agent server.** Follow the [WebRTC client setup](webrtc.md#connect-the-mac). The Mac needs the agent token and a route for media.
- **You run the server.** Start with a working vLLM deployment and [add the gateway](#add-the-gateway-to-vllm). Building the Mac client does not install vLLM or download model weights.

## Add the gateway to vLLM

**Run these steps on the model server.** The gateway uses private APIs in vLLM **0.35.0** and the DeepSeek turn format. The tested model is [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). Changing the model name alone does not adapt the gateway to another chat template.

1. Keep a copy of your working launcher. Check out the same freedive revision as the Mac. From the repository root, install the [requirements](../requirements.txt), including `aiortc`, in a dedicated vLLM environment. Use the interpreter that runs your model.

   ```sh
   uv pip install --python /path/to/vllm-env/bin/python -r requirements.txt
   ```

2. [Create a private token file](webrtc.md#run-the-agent-server) and configure any TURN or storage settings. Add the following exports **before** `vllm serve`. Replace `/path/to/freedive` with the absolute path of the directory containing `agent/`, `rtc/`, `server/` and `gateway/`.

   ```sh
   export VLLM_USE_RUST_FRONTEND=0
   export PYTHONPATH="/path/to/freedive${PYTHONPATH:+:$PYTHONPATH}"
   export FREEDIVE_TOKEN_FILE=/path/to/freedive/.state/rtc.token
   ```

3. Add `--middleware gateway.skydive_gateway.Gateway --worker-extension-cls gateway.worker.VisionWorker` to your existing `vllm serve` command. Use one API frontend process to own the WebRTC listener. Keep the model path and worker parallelism. Bind to `127.0.0.1` and restrict access to trusted clients. The default [GPU encoder](vision.md) requires local workers with CUDA peer access, a local checkpoint and space for the shared GPU buffer.
4. Check capacity using the table below. Restart vLLM with the new launcher when it is idle, then [connect the Mac](webrtc.md#connect-the-mac) and run `make rtc-motion` to verify the full pipeline.

| Setting | What to allow |
| --- | --- |
| Image count | One image per active display plus up to two extra images for a close-up and a recalled view. For two displays, allow at least four images. |
| Context length | Room for instructions, text and image tokens plus 4,096 tokens reserved for the reply. |
| Sequence slots | Two or more allow summarization during a task. One slot works for normal sessions with a pause for summarization. |
| Idle timeout | The gateway waits 24 hours between updates by default. Set `SKYDIVE_GATEWAY_IDLE_SECONDS` to a positive integer on the server to change it. Idle sessions can occupy a slot and GPU memory. |

The middleware sets `temperature=1.0`, `top_p=1.0`, disables reasoning and caps each reply at 4,096 tokens. This applies to actions, plans and summaries. Restart vLLM after updating the middleware. Restoring the previous launcher and restarting disables the embedded agent.

## Test without sharing your desktop

[Connect the Mac](webrtc.md#connect-the-mac) to the WebRTC service. The Mac reads the model name from the server. Live sessions and both [freedive benchmark runners](benchmarks.md) use the same signaling URL and token file.

| Command | What to check |
| --- | --- |
| `make rtc-probe` | The agent sees red and blue synthetic displays and clicks the center of display 2. |
| `make rtc-motion` | After a simulated click, the agent sees a new color. The probe checks [vision overlap](vision.md#verify-the-path) in the default mode. |
| `make check` | Local tests cover context continuation and compaction with scripted replies. They run without a model server. |

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| The URL is rejected | Use the loopback signaling URL, usually `ws://127.0.0.1:8100/rtc`. Keep the token in a private file. |
| Authentication succeeds but video never arrives | Check the [WebRTC route](webrtc.md#troubleshooting) and relay settings. The signaling tunnel handles connection setup. Media needs direct UDP or a TURN relay. |
| `Persistent inference failed` | Check the vLLM logs for a failed request. Use `make rtc-motion` to reproduce with synthetic video. |
| The first reply succeeds but the second fails | Check the vLLM version and DeepSeek chat template. The gateway checks the turn separator on later requests. |
| `Initial observation exceeds the model context` | Increase server context capacity or reduce the number of active displays. |
| Only multi-display tasks fail | Check the model server’s image limit against the number of active displays plus two. Restart after changes. |
| The connection expired during a pause | Resume or send a new instruction. The client can rebuild context from text memory and current screens. After a failure during execution, check the desktop before retrying. |

See [how sessions work](architecture.md#how-long-tasks-fit-in-memory) for the details of summarization and recovery.
