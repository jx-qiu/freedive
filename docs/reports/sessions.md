# Persistent sessions and task time

[All benchmarks](../benchmarks.md) · [Trial data](session-results.csv) · [Current gateway setup](../gateway.md)

An early version of freedive took a median **2.30 seconds** to finish a WebKit trial with a persistent session, compared with **4.94 seconds** using separate Responses requests. Both configurations completed 10 of 12 trials. These timings include failures and cover six offscreen tasks on one server.

## What changed

The Responses client sent the conversation as a new request on each turn. The session client kept an action request open and appended observations. It could reuse an unchanged image from the preceding turn.

Revision `6b6528e` supported both approaches and still used HTTP Responses for auxiliary calls. The [current implementation](../architecture.md) uses the gateway for actions, plans and summaries. This experiment predates that change.

| Metric | Responses | Persistent session |
| --- | ---: | ---: |
| Completions with a passing grade | 10/12 | 10/12 |
| Correct page state | 12/12 | 12/12 |
| Incorrect results accepted | 0 | 0 |
| Median time across all trials | 4.94 s | 2.30 s |
| Median time across successes | 3.97 s | 2.08 s |
| Mean reported input tokens per action turn | 1,671 | 1,022 |
| Median time to first text across action turns | 214 ms | 203.5 ms |
| Median time to first text on opening turns | 241.5 ms | 361.5 ms |
| JPEGs sent / available | 166/166 | 150/172 |

## How to interpret the difference

Each configuration ran the same six tasks twice, with the backend and task order reversed on the second pass. Each trial allowed 24 turns and 60 seconds. Generated cases used seed 17.

- Both configurations placed the shape correctly in `studio-drag` twice but failed to confirm it. Those two tasks consumed 48 turns per configuration, more than half the turns in each sample.
- The first reply took longer to start with a persistent session. The time to first text across all turns was much closer. The CSV lists per-trial medians, so it cannot recover the pooled or opening-turn medians above.
- Responses usage counted cached input tokens. The session counted only newly submitted tokens. These figures cannot tell us how much GPU work each approach required.

The model produced different action sequences under different decoding constraints. This small test leaves real Mac latency and behavior near the context limit unmeasured.

## Try the six tasks today

[Prepare your terminal](../benchmarks.md#prepare-your-terminal) and [install WebKit](../benchmarks.md#offscreen-webkit). Run the following in the same terminal from the repository root.

```sh
.venv/bin/python -m tests.headless --seed 17 --turns 24 --timeout 60 --trace \
  focus filter sort studio-pick studio-drag desk-pin
```

This runs the embedded agent over WebSocket once. To study the original comparison, use the code and dependencies from `6b6528e`, whose runner accepted `--backend responses` and `--backend session`.
