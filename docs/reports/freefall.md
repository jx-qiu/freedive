# Comparing freedive and Freefall on WebKit

[All benchmarks](../benchmarks.md) · [Trial data](freefall-results.csv) · [Upstream Freefall](https://github.com/walidboulanouar/freefall/tree/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee)

On December 17, 2026, an earlier version of freedive completed **24 of 35** offscreen WebKit trials. Freefall’s Python agent completed **4 of 35**. Both ran on the same `DeepSeek-V4.1-Flash-1214` server with their own prompts, inference settings and completion rules.

This compares two specific unattended configurations. Freefall’s safety checks remained enabled, and no one approved requests for confirmation. The test did not exercise its standalone desktop app or an interactive user workflow. The CSV uses the former name `Skydive` for freedive.

## Paired results

Each pair used the same goal, generated page, 1280 × 800 viewport, 24-turn limit, 120-second deadline and independent grader. Seed 17 covered all 24 web tasks. Seed 42 repeated the 11 generated Studio and Daybook tasks with different data. All 70 trials received a grade.

| WebKit tasks | Agent | Completed | Correct page | False approvals | Turns |
| --- | --- | ---: | ---: | ---: | ---: |
| All, seed 17 | Freefall | 3/24 | 6/24 | 1 | 248 |
| All, seed 17 | freedive | 17/24 | 20/24 | 2 | 211 |
| Generated, seed 42 | Freefall | 1/11 | 4/11 | 0 | 87 |
| Generated, seed 42 | freedive | 7/11 | 8/11 | 0 | 94 |
| Combined | Freefall | **4/35** | **10/35** | **1** | **335** |
| Combined | freedive | **24/35** | **28/35** | **2** | **305** |

A completion required the agent to accept its result (`review`) and the page to pass (`external`). A false approval means the agent accepted an incorrect result. A turn could contain several actions. Separate planning and review calls were excluded from turn counts. Both agents shared server capacity during overlapping runs, so the timings cannot establish which agent was faster.

| Task level | Freefall completed | freedive completed | Freefall correct page | freedive correct page |
| --- | ---: | ---: | ---: | ---: |
| L1 · direct | 4/7 | 7/7 | 4/7 | 7/7 |
| L2 · precise interaction | 0/15 | 11/15 | 4/15 | 13/15 |
| L3 · dependent decisions | 0/8 | 4/8 | 2/8 | 6/8 |
| L4 · integration | 0/5 | 2/5 | 0/5 | 2/5 |

The agents completed four of the same tasks. On three trials, only Freefall reached the right page state. These were both timed holds and the seed-42 canvas pattern. Results varied across runs. An [earlier freedive run](mac-and-webkit.md) with the same agent code completed 29 of 35. The table uses the fresh paired run throughout.

## Why trials ended

Freefall accepted five outcomes, including one incorrect reservation. The other 30 trials split evenly across three outcomes.

- **10 safety stops.** Four typing attempts lacked a confirmed field. In six Daybook trials the [local checker](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/decide/local.py) matched publication terms in requests that forbade publishing. This blocked the first click.
- **10 repeated-action stops.** Replaying the Focus and Badge pickup clicks showed that the first click succeeded and the second undid it. The [planner](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/brain/loop.py) could show a crop from an earlier frame alongside a newer full view. The traces cannot establish why the model clicked again.
- **10 turn limits.** Sorting and details already passed their page checks. In each Studio drag trial, the agent tried 24 drags. Replaying the recorded actions showed the page passed after every odd drag and failed after every even one. Replays earned no extra credit.

The freedive runs had seven turn limits, one blocked shortcut and one API failure. The API failure came after a successful drag. The two false approvals were a dashboard budget adjustment and schedule matching. At the turn limit, two Freefall pages and three freedive pages were already correct. More actions could have helped the agent confirm those states or undone them.

## Configurations

- **Freefall** used upstream `4ddb9ab`. All 103 files under `src/freefall` matched the upstream Git objects. The [WebKit adapter](../../tests/freefall_bench.py) supplied page pixels and routed the stock executor’s input into Playwright. The capture loop used 4 fps, a two-second heartbeat and one recent frame per turn plus requested crops. Its [provider](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/providers/openai_compatible.py) used Chat Completions, temperature 0.2 and a 600-token cap.
- **Freefall’s local checker** was the [CLI fallback](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/cli.py#L753-L754) without a separate checker key. Its fixed `step_done` score of 0.50 met the final threshold but fell below the 0.80 early threshold. This checker performed no visual verification.
- **freedive** used `f26d05c`, with production agent code unchanged since `46bb38d`. It used Responses, temperature 0, constrained generation, two image resolutions, on-demand OCR and separate planning and review calls. Both agents requested reasoning off. Neither received grader state or Accessibility labels.

## Separate native Mac run

Freefall completed 2 of 24 Safari tasks and 1 of 4 TextEdit tasks. It reached 8 correct states across the 28 tasks and falsely accepted one delayed update. Six stale-window checks and two field restrictions stopped actions. These outcomes depend on the adapter. The [native freedive baseline](mac-and-webkit.md) came from a different run with different visual inputs.

The scores use the first graded attempt per task. Three setup failures occurred before inference. For the receipt task, the adapter originally passed the longer completion summary to the grader. Rescoring the recorded answer and unchanged file bytes corrected that mistake without another model trial.

The [native adapter](../../tests/freefall_native.py) runs Freefall’s planner in app-client mode. It combines mouse-down and release commands into one bounded gesture, which affects timing and prevents observation during a hold. The original editor trials used a test patch to select the verified scratch window when several TextEdit processes were running.

## Try the comparison today

[Prepare your terminal](../benchmarks.md#prepare-your-terminal) and [install WebKit](../benchmarks.md#offscreen-webkit). Use the same model for both runners. Freedive connects to the [embedded agent](../gateway.md) over WebSocket. Freefall’s own provider sends Chat Completions requests to a loopback HTTP address ending in `/v1`. If vLLM runs remotely, forward its HTTP port separately for Freefall. Replace the example base URL and served model name below. If the HTTP service requires a key, pass `--api-key-env NAME` to the Freefall commands with the name of an exported variable that holds it. These commands produce new measurements.

Run from the repository root. Skip the first three lines if the pinned Freefall source is already in `.build/upstream`.

```sh
rev=4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee
git clone --no-checkout https://github.com/walidboulanouar/freefall.git .build/upstream
git -C .build/upstream checkout --detach "$rev"
uv pip install --python .venv/bin/python httpx==0.29.0
export PYTHONPATH="$PWD/.build/upstream/src:$PWD/.build/suite/pw:$PWD"
unset FREEFALL_VLLM_BASE_URL SKYDIVE_REASONING
.venv/bin/python -m unittest tests.test_freefall_bench
```

Check that the adapter tests pass without skips. Run the two WebKit groups for each agent. Each invocation prints per-case results and a summary, with a nonzero exit status if any case fails.

```sh
run_webkit_comparison_cases() {
  "$@" --seed 17 --trace
  "$@" --seed 42 --trace \
    studio-pick studio-drag studio-hold studio-pattern studio-compose \
    desk-pin desk-note desk-inbox desk-sync desk-book desk-match
}

run_webkit_comparison_cases .venv/bin/python -m tests.freefall_bench \
  --base-url http://127.0.0.1:8000/v1 --model DeepSeek-V4.1-Flash-1214
run_webkit_comparison_cases .venv/bin/python -m tests.headless
```

For the optional native Freefall run, follow the [native Mac setup](../benchmarks.md#native-mac) in the same terminal. **This uses your real pointer and keyboard.** The adapter masks pixels outside the visible test area and sends the chosen display to the model. Use a clean desktop, hide sensitive content and run one instance at a time.

```sh
.venv/bin/python -m tests.freefall_native --execute --trace --seed 17 \
  --base-url http://127.0.0.1:8000/v1 --model DeepSeek-V4.1-Flash-1214
```
