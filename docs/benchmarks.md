# Benchmark freedive

Start with **one offscreen task** to check that the agent can complete a goal. In `focus`, the agent turns on Focus mode in a sample dashboard. The test then asks the page whether Focus mode is on and whether the records are intact.

Both freedive runners stream H.264 over WebSocket to the [agent inside vLLM](architecture.md). The Mac executes returned commands and grades the result.

| Runner | Tasks | What the model sees | Where actions go |
| --- | ---: | --- | --- |
| [Offscreen WebKit](#offscreen-webkit) | 24 | A generated browser page | An isolated browser |
| [Native Mac](#native-mac) | 28 | Every active display | The Mac’s real pointer and keyboard |

[Read the scores](#read-the-scores) · [Choose tasks](#choose-tasks) · [Browse past results](#past-results)

## Prepare your terminal

[Connect to the agent server](websocket.md#connect-the-mac) and open the repository root in Terminal. Use the same URL as the live client. Replace the example IP with your server’s internal address. `make doctor` checks the Mac and tests the server with synthetic video. The offscreen runner needs a working server and can run without desktop permissions.

```sh
export FREEDIVE_URL=ws://192.0.2.10
make doctor
```

Direct Python commands use your shell environment. Only Make reads `local.mk`. Both runners accept `--url` and `--vision`. Leave `FREEDIVE_VISION` unset to follow the server. To fix the [vision mode](vision.md#choose-a-mode) across runs, use `--vision demand` (default) or `--vision overlap` for DeepSeek, or `--vision pixels` for Hy4 Flash.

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

The [WebKit runner](../tests/headless.py) creates a fresh browser context for each task and restricts requests to the local test page. It samples the 1280 × 800 page about every 80 ms, encodes those pixels as H.264 and sends the agent’s inputs to Playwright. It never captures your desktop. The browser input and capture methods affect timing and success rates.

## Native Mac

**This runner controls your desktop and streams every active display to the agent server.** Use a dedicated account or a clean desktop, hide sensitive content and notifications on every display, and check [Mac permissions](usage.md#troubleshooting) first. Physical input interrupts the agent.

After [preparing your terminal](#prepare-your-terminal), confirm that Screen Recording, Accessibility and Input Monitoring passed the Mac checks. Build the test helper.

```sh
make .build/fixture-guard
```

Run one case or all 28. Leave the desktop alone while each command runs.

```sh
.venv/bin/python -m tests.live_workspace --execute focus
```

```sh
.venv/bin/python -m tests.live_workspace --execute --seed 17
```

The [native runner](../tests/live_workspace.py) forwards the Mac’s H.264 stream directly. It opens a new Safari window for browser tasks. For file tasks, it opens scratch documents in TextEdit under `.build/sample-*`. The windows and files remain available for inspection.

A [test helper](../tests/FixtureGuard.swift) checks the foreground window and keyboard focus. The runner restricts shortcuts, apps and pointer targets and waits for each gesture to finish. For a timed mouse hold it waits for button release so the next move cannot turn into an unchecked drag. These checks can block a valid strategy, and they provide limited isolation. Normal live sessions let commands overlap timed holds and have no test window restrictions.

For browser tasks, the [masked runner](../tests/latency.py) decodes video on the Mac, masks pixels outside the visible fixture and encodes the result before streaming. It still uses the real pointer and keyboard. Run it on a clean desktop and specify browser cases explicitly.

```sh
.venv/bin/python -m tests.latency --execute --trace focus studio-pick
```

## Read the scores

Each case prints one JSON result. The last line totals the run. For example, if the agent turns on Focus mode but hits its turn limit before reporting completion, the case has `"external": true` and `"success": false`.

| Field | Meaning |
| --- | --- |
| `reported` | The agent reported completion with `done RESULT`. |
| `external` | An independent check of the page, saved file or exact answer passed. A missing grade is `null`. |
| `success` | Both checks passed. |
| `false_positive` | The agent claimed completion and the independent check failed. |
| `turns` | Visual decisions, including the completion turn. Plans and summaries are separate. |
| `seconds` | WebSocket connection, agent time and grading. Excludes opening the test page or document. |

A zero exit status means every requested case succeeded. On failure, check `status`, `skipped` and `ungraded`. A `boundary_*` status identifies an action blocked by the runner. A `fixture_error` means the runner could not establish a valid trial and stopped.

Add `--trace` before the case names to print actions and [turn metrics](development.md#find-the-source-of-a-delay). The [benchmark client](../tests/ws_bench.py) times an action from receipt through the local checks and execution. These timings include the cost of the test helper. Keep this output private and review the server’s [data retention settings](usage.md#privacy-and-saved-data).

## Choose tasks

Pass one or more names after the options, for example `studio-pick desk-inbox`. Each task starts a fresh WebSocket session with its own task memory. The defaults are `--turns 24 --timeout 120 --seed 17`. The timeout limits agent work in seconds per case. Connection setup has its own deadline. A failed connection stops the suite. The seed changes generated layouts and data, while the 13 Harbor Desk tasks stay fixed.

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
| Where does time go before the first token? | [Prefill measurements and synthetic probe](reports/prefill.md) |
| How long did the agent wait for a fresh image? | [Safari capture latency](reports/safari-latency.md) |
| How did another agent perform on the same pages? | [Freefall comparison](reports/freefall.md) |
