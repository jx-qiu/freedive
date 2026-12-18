# Connect a model server

The [freedive gateway](../gateway/skydive_gateway.py) hosts the [WebSocket service](websocket.md) and agent in the vLLM API process. The [embedded adapter](../gateway/embedded.py) passes selected images to the model in memory and keeps the conversation open between actions.

- **Someone else runs the agent server.** Follow the [WebSocket client setup](websocket.md#connect-the-mac). The Mac needs the server’s internal address.
- **You run the server.** Start with a working vLLM deployment and [add the gateway](#add-the-gateway-to-vllm). Building the Mac client does not install vLLM or download model weights.

## Add the gateway to vLLM

**Run these steps on the model server.** The gateway uses private APIs in vLLM **0.35.0** and the DeepSeek turn format. The tested model is [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). Changing the model name alone does not adapt the gateway to another chat template.

1. Keep a copy of your working launcher. Check out the same freedive revision as the Mac. From the repository root, install the [GPU server requirements](../requirements-gpu.txt) in a dedicated vLLM environment. Use the interpreter that runs your model. The default mode needs H.264 NVDEC support and the NVIDIA video driver libraries inside the server environment.

   ```sh
   uv pip install --python /path/to/vllm-env/bin/python -r requirements-gpu.txt
   ```

2. Choose the [internal interface](websocket.md#run-the-agent-server) for the agent. Replace the example IP with its address. Add the following exports **before** `vllm serve`. Replace `/path/to/freedive` with the absolute path of the directory containing `agent/`, `transport/`, `server/` and `gateway/`.

   ```sh
   export VLLM_USE_RUST_FRONTEND=0
   export PYTHONPATH="/path/to/freedive${PYTHONPATH:+:$PYTHONPATH}"
   export FREEDIVE_HOST=192.0.2.10
   ```

3. Add `--middleware gateway.skydive_gateway.Gateway --worker-extension-cls gateway.worker.VisionWorker` to your existing `vllm serve` command. Use one API frontend process to own the WebSocket listener. Keep the model path and worker parallelism. Bind the vLLM API to `127.0.0.1`. The separate agent socket listens on TCP port 80 at `FREEDIVE_HOST`. The default [GPU encoder](vision.md) requires local workers with CUDA peer access, a local checkpoint, room for one vision replica per rank and space for the shared GPU buffer on the decode device.
4. Check capacity using the table below. Restart vLLM with the new launcher when it is idle, then [connect the Mac](websocket.md#connect-the-mac) and run `make doctor` to check the connection and model.

| Setting | What to allow |
| --- | --- |
| Image count | One image per active display plus up to two extra images for a close-up and a recalled view. For two displays, allow at least four images. |
| Context length | Room for instructions, text and image tokens plus 4,096 tokens reserved for the reply. |
| Sequence slots | Two or more allow summarization during a task. One slot works for normal sessions with a pause for summarization. |
| Idle timeout | The gateway waits 24 hours between updates by default. Set `SKYDIVE_GATEWAY_IDLE_SECONDS` to a positive integer on the server to change it. Idle sessions can occupy a slot and GPU memory. |

The middleware sets `temperature=1.0`, `top_p=1.0`, disables reasoning and caps each reply at 4,096 tokens. This applies to actions, plans and summaries. Restart vLLM after updating the middleware. Restoring the previous launcher and restarting disables the embedded agent.

## Test without sharing your desktop

[Connect the Mac](websocket.md#connect-the-mac) to the WebSocket service. The Mac reads the model name from the server. Live sessions and both [freedive benchmark runners](benchmarks.md) use the same WebSocket URL.

| Command | What to check |
| --- | --- |
| `make doctor` | The Mac reports its permissions and displays. The model sees synthetic red and blue displays and sends a simulated click to the center of display 2. |
| `make gpu-probe` | The first frames and subsequent P-frames of two displays reach the model through NVDEC and GPU embedding descriptors. |
| `make motion` | After a simulated click, the agent sees a new color. The probe checks [vision overlap](vision.md#verify-the-path) in the default mode. |
| `make check` | Local tests cover context continuation and compaction with scripted replies. They run without a model server. |

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| The URL is rejected | Use a plain WebSocket URL such as `ws://192.0.2.10`. Check the [agent listener](websocket.md#troubleshooting). |
| `Persistent inference failed` | Check the vLLM logs for a failed request. Use `make motion` to reproduce with synthetic video. |
| The first reply succeeds but the second fails | Check the vLLM version and DeepSeek chat template. The gateway checks the turn separator on later requests. |
| `Initial observation exceeds the model context` | Increase server context capacity or reduce the number of active displays. |
| Only multi-display tasks fail | Check the model server’s image limit against the number of active displays plus two. Restart after changes. |
| The connection expired during a pause | Resume or send a new instruction. The client can rebuild context from text memory and current screens. After a failure during execution, check the desktop before retrying. |

See [how sessions work](architecture.md#how-long-tasks-fit-in-memory) for the details of summarization and recovery.
