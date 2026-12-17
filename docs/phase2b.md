# Phase 2B native Safari benchmark

On December 17, 2026, the median wait for an observation after input fell from **481 ms to 139 ms**. The new version was quicker on all 11 tasks both versions completed. The agent verified one fewer completion, and the independent grader found 14 correct outcomes on each version.

## Paired results

| Measure | Before | Phase 2B |
| --- | ---: | ---: |
| Verified completions | 12/16 (75%) | 11/16 (68.75%) |
| Correct final page | 14/16 (87.5%) | 14/16 (87.5%) |
| Incorrect results accepted | 0 | 0 |
| Decision turns | 120 | 117 |
| Total agent time across 16 trials | 162.00 s | 110.18 s |
| Median time for the 11 shared successes | 4.67 s | 3.36 s |
| Total time for those 11 | 80.73 s | 44.93 s |

Each trial has an independent page-state grade. A verified completion requires both an agent-approved result and a passing grade. Task time includes inference, execution and review from the start of the agent through the final page check. It excludes loading and resetting the fixture. Time spent on failures depends on how the agent stopped. Large changes in turn count also affect total time. For example, `details` took 16 turns before and six after.

The [per-trial CSV](phase2b-results.csv) has one row per version and task. Each timing column in milliseconds contains a space-separated list of the samples in order. The following table pools observations, with the median and nearest-rank 95th percentile in each cell.

| Timing in ms | Before p50 / p95 | Phase 2B p50 / p95 |
| --- | ---: | ---: |
| Observation wait, all turns | 287.5 / 527 | 126 / 199 |
| Observation wait after input | 481 / 907 | 139 / 199 |
| Fixture guard time inside those observations | 181.1 / 350.2 | 96.5 / 114.9 |
| Estimated display age at request after input | 77 / 98 | 71.5 / 105 |
| Estimated window age at request after input | 108 / 121 | 118 / 140 |
| Window validation before pointer dispatch | 169 / 185 | 108 / 179 |
| Command acknowledgment wait | 23 / 272.5 | 16.4 / 271.4 |
| Model request to first physical command | 333 / 514 | 242 / 496 |

Post-input observations follow a turn containing at least one command with a returned acknowledgment. There were 59 before and 66 after. Median post-input wait fell in all 16 task pairs. `frame_wait_ms` measures the call to `observe`. The local Safari guard runs on every window read, including repeated reads during baseline settling. Avoiding extra checks on duplicate observations accounts for part of the improvement. Guard time can overlap display capture. Subtracting it would give a misleading estimate of unguarded performance.

The selected window image was typically 10 ms older at model request. Previously the last screenshot was taken late in the settling loop. Phase 2B can select a window image while the display and fixture guard are still pending. Both ages are estimates based on native timestamps and local receipt times. The harness replaces the display pixels with gray while preserving the timing of the real display frame. The model latency column depends on the generated commands and prompt history, which changed across trials.

## Correctness and repeat trials

* Both versions reached the correct state for `desk-sync` and `desk-note`. The sync run hit the turn cap. The fixture rejected a shortcut in the note run. Neither earned completion credit.
* The page grader passed `studio-drag` only after the change. The agent did not verify the result on either run. Both versions missed `desk-match`.
* `triage` passed before and failed after. The new run repeatedly clicked (865, 224) in the window grid. The successful baseline started at (865, 204). In the failed run the first click was followed by a changed image, then 14 turns with unchanged images. The first aim difference preceded any post-input observation.

Three additional `triage` runs per version were kept separate from the 16 pairs.

| Version | Repeat 1 | Repeat 2 | Repeat 3 |
| --- | --- | --- | --- |
| Before | Pass, 8.83 s | Pass, 15.50 s | Pass, 5.73 s |
| Phase 2B | Pass, 5.84 s | Model stop, 7.43 s | Model stop, 7.39 s |

The two failed repeats also chose (865, 224) on their first action. A separate local comparison of a screenshot and three stream frames of one static 1280 × 814 fixture found raw pixel differences above 20 channel levels only within the top-left window controls, at x=13–70 and y=15–29. This check found no page-wide coordinate shift. It cannot isolate the effects of JPEG encoding, timing text or model variability. The accuracy difference merits more trials. No prompt, action rule or target correction was added for these tasks.

## Method and reproduction

Both versions used the same forwarded `DeepSeek-V4.1-Flash-1214` persistent vLLM session protocol on the same Mac. The frozen baseline used `ba6c12f` and its original native binary. The candidate included the concurrent desktop lock/resume work that landed as `a7990cc`. The desktop stayed unlocked for all graded trials. After the paired runs, timing bookkeeping and decoder reuse were refactored, and a superseded reader is released before a new window read. The repeat trials used the rebuilt client.

[The harness](../tests/latency.py) opened a disposable Safari window on the secondary display. All 237 turns reported the target on another display. It sent only the guarded browser window, a gray display image and sanitized app metadata to inference. The primary display remained active locally. The normal action view of the window was 1258 × 800. Of 117 candidate observations, 116 used a continuous stream sample and one used a high-resolution inspection. None used screenshot fallback. The display decoder reported zero drops during the paired run.

Build each version with `make setup .build/fixture-guard`. Use the same harness for both. For a baseline checkout without the harness, point `PYTHONPATH` at that checkout and use the absolute path to the candidate’s `tests/latency.py` with Python's `-P` flag. Each checkout needs its own native binary. The current harness requires an unlocked desktop, Screen Recording, Accessibility and Input Monitoring. It uses the real pointer and keyboard and masks display pixels outside the visible fixture. Its timings are separate from these historical trials. Use the configured local gateway and leave the disposable window alone during the run.

```sh
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
export PYTHONPATH="$PWD"
.venv/bin/python -P tests/latency.py --execute --trace --seed 17 --timeout 55 --turns 16 \
    focus complete filter sort details studio-pick studio-drag studio-hold desk-pin desk-sync
.venv/bin/python -P tests/latency.py --execute --trace --seed 17 --timeout 55 --turns 16 \
    desk-note desk-inbox desk-book desk-match triage rollup
```

The first group ran baseline first and the second ran candidate first. A nonzero exit is expected when any case fails. Each task had a fresh page, memory and model session. The groups cover direct interactions, multi-step work, delayed updates, gestures and reasoning across four difficulty levels. Each main pair has one trial per version. These results describe the guarded browser workload. They do not establish performance on other applications or free-form desktop tasks.
