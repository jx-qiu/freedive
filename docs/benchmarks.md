# Benchmark freedive

Start with **one offscreen task** to check that the agent can complete a goal. In `focus`, the agent turns on Focus mode in a sample dashboard. The test then asks the page whether Focus mode is on and whether the records are intact.

Both runners send images to your [model gateway](gateway.md). For a local demo without a model, run `make demo` from the repository root.

| Runner | Tasks | What the model sees | Where actions go |
| --- | ---: | --- | --- |
| [Offscreen WebKit](#offscreen-webkit) | 24 | A generated browser page | An isolated browser |
| [Native Mac](#native-mac) | 28 | Every active display | The Mac’s real pointer and keyboard |

[Read the scores](#read-the-scores) · [Choose tasks](#choose-tasks) · [Browse past results](#past-results)

## Prepare your terminal

Run these commands from the repository root. Replace the example address and model with the values for your [gateway](gateway.md). Direct Python commands do not read `local.mk`. If your server requires a key, export `SKYDIVE_API_KEY` or set `SKYDIVE_API_KEY_ENV` to the name of an exported variable that holds it.

```sh
make .venv/.installed
export SKYDIVE_BASE_URL=http://127.0.0.1:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
```

## Offscreen WebKit

Install Playwright and its WebKit browser under the ignored `.build/` directory. Keep the same terminal open for the commands below.

```sh
uv pip install --python .venv/bin/python --target .build/suite/pw playwright==1.66.0
export PYTHONPATH="$PWD/.build/suite/pw:$PWD"
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.build/suite/browsers"
.venv/bin/python -m playwright install webkit
```

Try the dashboard task. Look for `"success": 1` in the last line.

```sh
.venv/bin/python -m tests.headless focus
```

Omit case names to run all 24 browser tasks.

```sh
.venv/bin/python -m tests.headless --seed 17
```

The [WebKit runner](../tests/headless.py) creates a fresh browser context for each task and restricts requests to the local test page. It sends a 1280 × 800 page image, inserts text directly and waits 80 ms before sampling the page. It never captures your desktop. These differences affect both timing and success rates.

## Native Mac

**This runner controls your desktop and sends images of all active displays to the model.** A loopback address can forward them to another machine. Use a dedicated account or a clean desktop, hide sensitive content and notifications on every display, and check the [macOS permissions](../README.md#2-check-permissions) first. Physical input interrupts the agent.

After [preparing your terminal](#prepare-your-terminal), build the client and test helper. Check that Screen Recording, Accessibility and Input Monitoring are enabled.

```sh
make setup .build/fixture-guard
make doctor
```

Run one case or all 28. Leave the desktop alone while each command runs.

```sh
.venv/bin/python -m tests.live_workspace --execute focus
```

```sh
.venv/bin/python -m tests.live_workspace --execute --seed 17
```

The [native runner](../tests/live_workspace.py) opens a new Safari window for browser tasks. For file tasks, it opens scratch documents in TextEdit under `.build/sample-*`. The windows and files remain available for inspection.

A [test helper](../tests/FixtureGuard.swift) checks the foreground window and keyboard focus. The runner restricts shortcuts, apps and pointer targets and waits for each action to finish. These checks can block a valid strategy, and they provide limited isolation. Normal live sessions have different timing and no test window restrictions.

## Read the scores

Each case prints one JSON result. The last line totals the run. For example, if the agent turns on Focus mode but hits its turn limit before reporting completion, the case has `"external": true` and `"success": false`.

| Field | Meaning |
| --- | --- |
| `reported` | The agent reported completion with `done RESULT`. |
| `external` | An independent check of the page, saved file or exact answer passed. A missing grade is `null`. |
| `success` | Both checks passed. |
| `false_positive` | The agent claimed completion and the independent check failed. |
| `turns` | Visual decisions, including the completion turn. Plans and summaries are separate. |
| `seconds` | Agent time plus grading, excluding setup. |

A zero exit status means every requested case succeeded. On failure, check `status`, `skipped` and `ungraded`. A `boundary_*` status identifies an action blocked by the runner. A `fixture_error` means the runner could not establish a valid trial and stopped. Add `--trace` before the case names for detailed actions and metrics. Treat that output as private.

## Choose tasks

Pass one or more names after the options, for example `studio-pick desk-inbox`. Each task starts with fresh memory. The defaults are `--turns 24 --timeout 120 --seed 17`. The timeout is in seconds per agent run. The seed changes generated layouts and data, while the 13 Harbor Desk tasks stay fixed.

| Test and grader | What it checks | Case names |
| --- | --- | --- |
| [Harbor Desk](../tests/workspace.py) | Records, sorting, drag order, saved forms and totals across 16 rows | `focus`, `complete`, `filter`, `sort`, `reorder`, `create`, `details`, `handoff`, `triage`, `copy`, `compare`, `adjust`, `rollup` |
| [Studio](../tests/studio.py) | Canvas selection, placement, press duration and recreating a hidden layout | `studio-pick`, `studio-drag`, `studio-hold`, `studio-pattern`, `studio-compose` |
| [Daybook](../tests/desk.py) | Chinese text, private notes, conflicting instructions, delayed updates and simulated reservations | `desk-pin`, `desk-note`, `desk-inbox`, `desk-sync`, `desk-book`, `desk-match` |
| [TextEdit](../tests/file_tasks.py) | Reading an exact reference, saving edits and copying data from Safari without changing the source | `file-read`, `file-replace`, `file-edit`, `file-transfer` |

The [runner](../tests/live_workspace.py) assigns levels before testing. L1 covers direct actions, L2 precise interactions, L3 dependent decisions and L4 information from multiple views or apps. A higher level does not guarantee a lower success rate.

## Past results

These reports describe earlier revisions. **There is no published 28-task score for the current agent.** Historical runs used a separate reviewer. Today the agent decides when to finish, and the runner still checks the result independently.

| Question | Report |
| --- | --- |
| How often did the agent finish a task correctly? | [Mac and WebKit results](reports/mac-and-webkit.md) |
| Why can a correct page still count as a failure? | [Original dashboard study](reports/dashboard.md) |
| How did persistent sessions affect task time? | [Six WebKit tasks](reports/sessions.md) |
| How long did the agent wait for a fresh image? | [Safari capture latency](reports/safari-latency.md) |
| How did another agent perform on the same pages? | [Freefall comparison](reports/freefall.md) |
