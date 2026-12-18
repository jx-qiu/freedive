# Waiting for a fresh Safari image

[All benchmarks](../benchmarks.md) · [Trial data](phase2b-results.csv)

In a December 17, 2026 experiment, freedive switched from taking repeated screenshots to selecting frames from a continuous window stream. The median wait for an observation after input fell from **481 ms to 139 ms** across 16 Safari tasks. Both versions reached 14 correct page states. The streaming version confirmed one fewer completion.

This measured the wait for the next observation in a guarded test window. End-to-end task time also includes model replies, input and grading. The [current desktop client](../architecture.md) has changed since this experiment.

## Results

The two versions completed 11 of the same tasks. The streaming version was quicker on all 11. Differences in turn counts also affected the timings. For example, `details` took 16 turns before and six after.

| Measure | Before | Streaming |
| --- | ---: | ---: |
| Completions with a passing grade | 12/16 | 11/16 |
| Correct final page | 14/16 | 14/16 |
| Incorrect results accepted | 0 | 0 |
| Decision turns | 120 | 117 |
| Total time across 16 trials | 162.00 s | 110.18 s |
| Median time for the 11 shared successes | 4.67 s | 3.36 s |
| Total time for those 11 | 80.73 s | 44.93 s |

Each trial included inference, execution, review and the final independent page check. Loading and resetting the page happened outside the timer. The main experiment used one attempt per task and version.

## Where time went

The [CSV](phase2b-results.csv) labels the streaming version `after`. Each timing column contains a space-separated list of samples in order. Each cell below shows the median and the nearest-rank 95th percentile across pooled samples in milliseconds.

| Measurement | Before (p50 / p95) | Streaming (p50 / p95) |
| --- | ---: | ---: |
| Observation wait, all turns | 287.5 / 527 | 126 / 199 |
| Observation wait after input | 481 / 907 | 139 / 199 |
| Test window checks during those observations | 181.1 / 350.2 | 96.5 / 114.9 |
| Estimated display image age at request after input | 77 / 98 | 71.5 / 105 |
| Estimated window image age at request after input | 108 / 121 | 118 / 140 |
| Window validation before pointer dispatch | 169 / 185 | 108 / 179 |
| Command acknowledgment wait | 23 / 272.5 | 16.4 / 271.4 |
| Model request to first physical command | 333 / 514 | 242 / 496 |

The runner counted an observation as following input if the preceding turn received at least one command acknowledgment. It recorded 59 such observations before and 66 after. Each of the 16 task pairs showed a lower median wait.

The earlier client checked the test window repeatedly as the page settled. Streaming avoided some of those checks. Window checks can overlap display capture, so subtracting their duration would overstate the savings. The selected window image was typically 10 ms older at request time because the stream could supply it before display capture and validation finished.

## Where completion differed

- Both versions reached the right page in `desk-sync` and `desk-note`. The first hit the turn limit and the second used a blocked shortcut. Neither received completion credit.
- Only the streaming version reached the right page in `studio-drag`. Neither confirmed completion. Both versions missed `desk-match`.
- The earlier version passed `triage`. The streaming version clicked at (865, 224) instead of (865, 204), then repeated ineffective actions. The first click differed before either version had waited for a new observation.

Three additional `triage` attempts per version stayed separate from the main results.

| Version | Repeat 1 | Repeat 2 | Repeat 3 |
| --- | --- | --- | --- |
| Before | Pass, 8.83 s | Pass, 15.50 s | Pass, 5.73 s |
| Streaming | Pass, 5.84 s | Model stop, 7.43 s | Model stop, 7.39 s |

Both failed repeats picked the same lower point. Comparing one screenshot and three stream frames of a static page showed no page-wide coordinate shift. These trials cannot distinguish the effects of encoding, timing text and model variability.

## Test conditions

Both versions ran on the same unlocked Mac with a forwarded `DeepSeek-V4.1-Flash-1214` session. The baseline used `ba6c12f` and its native binary. The streaming build included the lock and resume changes from `a7990cc`. The repeat trials used a rebuilt client after changes to timing, decoder reuse and window reads.

Safari ran on the secondary display. The model received the guarded window, normally at 1258 × 800, a gray display image and limited app metadata. The streaming build used 116 stream samples and one detailed inspection across 117 observations. No screenshot fallback or display decoder drops were recorded.

## Run these tasks today

Follow the [native Mac setup](../benchmarks.md#native-mac) and use a clean, unlocked desktop. The [current timing runner](../../tests/latency.py) captures every display, masks areas outside the visible test content on the Mac and re-encodes H.264 for WebSocket. It uses the real pointer and keyboard. Hide sensitive content and leave the desktop alone during each run.

Run these groups from the repository root. Specify browser cases explicitly because the timing runner excludes TextEdit. A failed case makes the command exit with a nonzero status.

```sh
.venv/bin/python -m tests.latency --execute --trace --seed 17 --timeout 55 --turns 16 \
  focus complete filter sort details studio-pick studio-drag studio-hold desk-pin desk-sync
```

```sh
.venv/bin/python -m tests.latency --execute --trace --seed 17 --timeout 55 --turns 16 \
  desk-note desk-inbox desk-book desk-match triage rollup
```

The original comparison ran the baseline first for the first group and the streaming client first for the second. Each task started with a fresh page, memory and model session. To compare older checkouts, build each native binary separately and use the same compatible runner for both. Current timings describe the current runner and client.
