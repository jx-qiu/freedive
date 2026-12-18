# freedive documentation

Follow the [quickstart](../README.md#quickstart) to connect your Mac. Run `make doctor` to check permissions and test the server with synthetic displays. Run `make live` when you’re ready to share your screens and let freedive control your Mac.

## Use freedive

| I want to… | Start here |
| --- | --- |
| Give the agent its first task | [Steer a live session](usage.md#steer-a-live-session) |
| Connect my Mac to an agent server | [WebSocket setup](websocket.md) · [Client settings](usage.md#configuration) |
| Set up my own server | [Enable WebSocket inside vLLM](websocket.md) · [Configure the vLLM launcher](gateway.md#add-the-gateway-to-vllm) |
| Tune image processing | [On-demand GPU encoding, speculative encoding and RGB input](vision.md) |
| Check what gets sent and stored | [Privacy and saved data](usage.md#privacy-and-saved-data) |
| Try a task without clicking or typing | [Preview an instruction](usage.md#preview-an-instruction) |
| Pause, correct or continue a task | [Steer a live session](usage.md#steer-a-live-session) |
| Save settings or set a time limit | [Configuration](usage.md#configuration) |
| Resume a previous session or run a single instruction | [Command line](usage.md#command-line) |
| Fix a setup problem | [Mac and permissions](usage.md#troubleshooting) · [WebSocket](websocket.md) · [Model connection](gateway.md#troubleshooting) |

## Work on freedive

- [How freedive works](architecture.md) follows an instruction from screen capture through the model to a click.
- [Model action reference](actions.md) explains the commands you’ll see in traces.
- [Development and debugging](development.md) covers local tests, request traces and timing measurements.
- [Benchmarks](benchmarks.md) explains how to run and score tasks. [Historical results](benchmarks.md#past-results) link to the experiments and their data.

[MIT License](../LICENSE) · [Freefall notice](FREEFALL-LICENSE.txt)
