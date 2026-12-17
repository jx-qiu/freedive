# Freefall and Skydive on DeepSeek Flash

On December 17, 2026, Freefall completed **4/35** WebKit trials and Skydive completed **24/35**. Counting only the independent page checks, Freefall reached **10/35** correct outcomes and Skydive reached **28/35**. The difference persisted even when the agents' own completion checks were ignored.

## Paired WebKit trials

Both agents ran the [same suite](benchmarks.md) on the same forwarded `DeepSeek-V4.1-Flash-1214` server. Every trial used the same goal, page generator, 1280 × 800 viewport, 24-turn cap, 120-second deadline and independent grader as its counterpart. Each started in a fresh local-only WebKit context with no grader information or Accessibility labels. The first run used 13 fixed dashboard tasks and 11 generated tasks with seed 17. The second used those 11 templates again with seed 42. All 70 trials received a grade.

| WebKit cases | Agent | Completed | Correct page | False approvals | Decision turns |
| --- | --- | ---: | ---: | ---: | ---: |
| All, seed 17 | Freefall | 3/24 | 6/24 | 1 | 248 |
| All, seed 17 | Skydive | 17/24 | 20/24 | 2 | 211 |
| Generated, seed 42 | Freefall | 1/11 | 4/11 | 0 | 87 |
| Generated, seed 42 | Skydive | 7/11 | 8/11 | 0 | 94 |
| Combined | Freefall | **4/35** | **10/35** | **1** | **335** |
| Combined | Skydive | **24/35** | **28/35** | **2** | **305** |

Completed means the agent accepted its result and the independent grader passed. A false approval means the agent accepted a wrong result. In the [per-trial CSV](freefall-results.csv), `review` records agent acceptance, `external` records independent correctness and `success` requires both. The acceptance mechanisms differ across agents.

| Difficulty | Freefall completed | Skydive completed | Freefall correct page | Skydive correct page |
| --- | ---: | ---: | ---: | ---: |
| L1 · direct | 4/7 | 7/7 | 4/7 | 7/7 |
| L2 · focused interaction | 0/15 | 11/15 | 4/15 | 13/15 |
| L3 · dependent decisions | 0/8 | 4/8 | 2/8 | 6/8 |
| L4 · integration | 0/5 | 2/5 | 0/5 | 2/5 |

Skydive completed 20 pairs that Freefall missed. Both completed four and both missed 11. On page state alone, Skydive alone succeeded in 21, Freefall alone in three, both in seven and neither in four. The three Freefall advantages were both timed holds and the seed-42 pattern on the canvas.

### What happened

Freefall accepted five outcomes. One failed the independent reservation check. The other 30 trials split evenly across three stopping conditions.

* **10 safety stops.** Four typing attempts lacked a confirmed focused field. In six Daybook trials the checker rejected the first click. For both seeds, the goals for note, inbox and match explicitly forbid publication. Freefall's [offline checker](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/decide/local.py) matched the publication words in those instructions, including Chinese. Its score on those three goals alone was 4/4, compared with 0/4 on the three other Daybook goals. No one approved prompts on either agent's behalf.
* **10 repeated-action stops.** The first click on each of Focus mode and Badge pickup passed its grader in an isolated replay of the recorded actions. The second identical click undid it. Freefall then refused a third attempt. In the replay, the first visual changes scored 0.72 and 0.41 against the default 1.5 frame threshold. Both actual second turns had a newer full frame by then. The [planner loop](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/brain/loop.py) also crops an `inspect` in the same action batch from the original turn image. That can show an older close-up beside an updated full view. The traces do not establish which image caused the model to repeat the click.
* **10 turn limits.** Sorting and details were already correct when their budgets ran out. In each Studio drag trial Freefall sent 24 drags. When I replayed all 48 recorded gestures on fresh WebKit fixtures with the stock executor, the independent grader passed after every odd-numbered drag, including the first, and failed after every even-numbered drag, including the last. The model could locate and move the shape. It failed to stop at the right time. The replays are diagnostic and earn no extra credit.

Skydive had seven turn limits, one blocked shortcut and one API error during the seed-42 drag trial. That drag passed the independent check. The two false approvals were dashboard adjustment and seed-17 schedule matching. The [earlier Skydive run](benchmarks.md) completed 29/35 with the same agent code. The table uses the fresh run throughout. Each pair is one trial per agent, and the two seeds reuse templates. This is a comparison of these configurations on a small suite.

### Turn budget

At the time of this comparison the live Skydive app allowed 1,000 turns. Both benchmark runners used 24 turns and 120 seconds to preserve the original protocol. Only 10/35 Freefall trials and 7/35 Skydive trials reached turn 24. Of those, two and three respectively already passed the page check. The median elapsed time among the capped Freefall cases was 48.48 seconds. Raising just the turn limit would leave the time limit in effect, and extra turns could also undo correct states. A useful follow-up would run all pairs again at 48 turns and 240 seconds, reporting gains and regressions separately. The results here measure only the original budget.

## Native Mac run

| Seed 17 | Completed | Independently correct | False approvals |
| --- | ---: | ---: | ---: |
| Safari | 2/24 | 7/24 | 1 |
| TextEdit and transfer | 1/4 | 1/4 | 0 |
| Freefall total | **3/28** | **8/28** | **1** |

Freefall completed filtering, selecting the red diamond and reading the receipt. Five other states passed the independent grader without an accepted completion. These were sorting, details, dragging, the timed hold and the fallback reservation. The agent incorrectly accepted the delayed update. Six actions, including both file-editing attempts, stopped at a stale-window check and two stopped at a field boundary. Those eight outcomes depend on the test client. The previous 21/28 native Skydive baseline was a different revision and run. The WebKit comparison above is the paired result.

The first attempt to select the editor timed out before inference. Two transfer setups also ended before inference. The isolated client was missing the local text-recognition executable, and setup succeeded after I restored it. I counted the first graded attempt for each case and excluded these three setup failures. I also corrected one adapter error by passing the recorded Freefall `answer` and unchanged receipt bytes to the original grader. The initial adapter had supplied the longer `done` summary. No extra model trial was scored.

The [native adapter](../tests/freefall_native.py) uses Freefall's stock Python planner in app-client mode. The suite's guarded Swift client supplies the current test window and accepts whole commands. Visual observations are window pixels, without the rest of the desktop, Accessibility labels or Skydive history. The harness checks window identity, keyboard focus and allowed inputs. It combines separate mouse-down and release commands into one bounded hold or drag. This changes gesture timing and prevents observation during a held gesture. The four editor trials used a [fixture-only patch](../tests/fixture-textedit.patch) to target the verified scratch window when multiple TextEdit processes were running. The [previous native Skydive measurements](benchmarks.md#native-desktop) used display images and Accessibility information.

## What ran

* **Freefall** used [upstream 4ddb9ab](https://github.com/walidboulanouar/freefall/tree/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee). All 103 files under `src/freefall` matched the Git objects. The [WebKit adapter](../tests/freefall_bench.py) provides pixels and posts the stock executor's OS events into Playwright. It uses the original planner, prompts, parser, capture loop, safety gate and completion logic. Capture uses 4 fps, a 2 s heartbeat and one recent frame per turn plus requested crops. The [vLLM provider](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/providers/openai_compatible.py) uses Chat Completions, temperature 0.2 and a 600-token cap.
* **Freefall's checker** used `local`, the [CLI fallback without a separate checker key](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/cli.py#L753-L754). It returns 0.50 for `step_done`, equal to the final acceptance threshold and below the 0.80 early threshold. It does no visual verification. Safety confirmations remained enabled and unattended requests went unapproved. A human accepting prompts, an Accessibility element table or a separate decision model could change these results.
* **Skydive** used `f26d05c` with unchanged production agent code since `46bb38d`. That version used Responses, temperature 0, constrained action generation, two image resolutions, local OCR on request, and separate planning and review calls. Both agents requested reasoning off. The server listed the requested model, and a separate Chat Completions probe using Freefall's payload reported zero reasoning tokens.
* **Limits.** This measures the agents with their own inference and context policies. A decision turn can contain multiple actions and excludes separate planner or reviewer calls. The headless runs overlapped on the same server, so elapsed times in the CSV should not be treated as a speed comparison. The benchmark uses the upstream Python agent with test adapters. It does not measure the standalone Freefall desktop app, interactive confirmations or unrestricted computer use.

## Reproduce

On Apple silicon, follow [WebKit setup](benchmarks.md#optional-webkit-control) and start the forward to the [vLLM gateway](sessions.md). Use a clean upstream source directory separate from the patched Swift checkout. These commands use the repository's Python environment and its optional Playwright installation. Skip the clone and checkout if the pinned sources are already extracted at `.build/upstream/src`. Use the benchmark revision for the corrected answer handling.

```sh
rev=4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee
git clone --no-checkout https://github.com/walidboulanouar/freefall.git .build/upstream
git -C .build/upstream checkout --detach "$rev"
uv pip install --python .venv/bin/python httpx==0.29.0
export PYTHONPATH="$PWD/.build/upstream/src:$PWD/.build/suite/pw:$PWD"
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.build/suite/browsers"
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
unset SKYDIVE_API_KEY SKYDIVE_API_KEY_ENV FREEFALL_VLLM_BASE_URL
.venv/bin/python -m unittest tests.test_freefall_bench
for runner in freefall_bench headless; do
  .venv/bin/python -m tests.$runner --seed 17 --trace
  .venv/bin/python -m tests.$runner --seed 42 --trace \
    studio-pick studio-drag studio-hold studio-pattern studio-compose \
    desk-pin desk-note desk-inbox desk-sync desk-book desk-match
done
```

The runners print one JSON object per case and a final count. They exit nonzero when any case misses either check. Omit `--trace` to suppress action logs. Run only one live Freefall instance at a time.

For the optional native run, use a clean Mac desktop with screen recording and Accessibility permissions. The runner opens a disposable Safari window and creates scratch documents in TextEdit. The client sends background input, though apps can still bring themselves forward. The loopback endpoint may forward window images to another machine. Keep personal work away from the test windows.

```sh
make setup .build/fixture-guard
.venv/bin/python -m tests.freefall_native --execute --trace --seed 17 \
  focus complete filter sort reorder create details handoff triage copy compare adjust rollup \
  studio-pick studio-drag studio-hold studio-pattern studio-compose \
  desk-pin desk-note desk-inbox desk-sync desk-book desk-match
```

For the four file tasks, build a separate test client from the same Swift revision. This keeps the window selection change out of the app and the upstream Python checkout. Run from the repository root in the same shell.

```sh
rig=$(mktemp -d "$PWD/.build/file-rig.XXXXXXXX")
mkdir -p "$rig/.build/freefall"
git archive HEAD agent native tests | tar -x -C "$rig"
git -C .build/freefall archive e369e3ecf6733df6e6de389d2050f487c8f361cf app | tar -x -C "$rig/.build/freefall"
patch -s -p1 -d "$rig/.build/freefall" < "$rig/native/freefall.patch"
cp "$rig"/native/{DesktopObservation,WindowStream,DesktopAccess,ControlHost,SyntheticFocus}.swift "$rig/.build/freefall/app/Sources/FreefallClient/"
cp .build/fixture-guard "$rig/.build/"
patch -s -p1 -d "$rig" < "$rig/tests/fixture-textedit.patch"
swift build --package-path "$rig/.build/freefall/app" --product freefall-client -c debug
PYTHONPATH="$rig:$PYTHONPATH" .venv/bin/python -P -m tests.freefall_native \
  --execute --trace --seed 17 file-read file-replace file-edit file-transfer
```
