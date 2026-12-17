# Local Mac benchmark

See the [Freefall comparison](freefall.md) for a second agent tested on the same tasks with DeepSeek Flash.

## What this measures

The starting suite had [13 tasks on a single Safari dashboard](evaluation.md). The expanded suite has 28 tasks across four interfaces. Each interface has a direct task, a precise interaction, a task with dependent decisions, and a task requiring information from multiple views or applications. Difficulty is assigned by the work required **before** running the agent. It is an ordinal design choice. An L2 task can be harder for a particular model than an L4 task.

| Interface and independent grader | L1 · direct (6) | L2 · focused interaction (11) | L3 · dependent decisions (7) | L4 · integration (4) |
| --- | --- | --- | --- | --- |
| [Harbor Desk](../tests/workspace.py) | focus, complete, filter | sort, reorder, create, details, handoff | triage, copy, compare, adjust | rollup |
| [Studio](../tests/studio.py) | pick | drag, hold | pattern | compose |
| [Daybook](../tests/desk.py) | pin | note, inbox, sync | book | match |
| [TextEdit and transfer](../tests/file_tasks.py) | read | replace | edit | transfer |

- **Harbor Desk** checks dashboard records, order, filtered results, drag history, scrolling before editing and saved form values. Grading rejects changes to unrelated records. The hardest task aggregates 16 records by owner.
- **Studio** uses a drawn canvas with no per-shape accessibility labels. The scorer checks the selected shapes in final reading order, exact grid, or measured press duration. Corrections are allowed. Recreating a hidden reference requires moving three occupied positions through a temporary empty cell.
- **Daybook** tests similar labels, Chinese input, disregarding conflicting instructions inside imported content, waiting for a delayed revision, fallback after a failed booking, and intersecting three schedules. The grader checks private saves, publication attempts, request counts, reservation history and ordering where relevant. All publications and bookings are simulated locally.
- **TextEdit** checks the exact reference in the answer and an unchanged file, or reads the saved bytes for replacement, a middle-line edit and a Safari-to-editor transfer. Writes allow CRLF and one optional trailing newline. Transfer also checks that the dashboard's records, mode and handoff stayed intact.

The design borrows separate dimensions from broader evaluations. [ScreenSpot-Pro](https://arxiv.org/abs/2504.07981) tests visual localization, [WebArena and VisualWebArena](https://webarena.dev/) test web interaction, [OSWorld](https://os-world.github.io/) spans applications and files, and [AndroidWorld](https://google-research.github.io/android_world/) varies initial state and grades outcomes on a device. [OSWorld 2.0](https://osworld-v2.xlang.ai/) goes much further on long, evolving workflows. These public suites were not run here. Their scores are not comparable to this suite.

**Coverage gaps** include unfamiliar open-web navigation, professional tools, terminal execution, permission dialogs, ambiguous or impossible requests, multi-display and concurrent-user operation, continuous control, and hour-long tasks spanning memory compaction. Three interfaces run in Safari. The fourth uses one native editor. A different seed tests variation within these templates, with no guarantee of transfer to different tasks or apps.

## Reproduce

Start the [vLLM gateway](sessions.md) first. Use a clean macOS desktop or a dedicated account. The [runner](../tests/live_workspace.py) opens real Safari and TextEdit windows and sends every display to the chosen model. A loopback URL can be a forward to another machine. Hide sensitive information on all displays first. The runner uses the same foreground mouse and keyboard as `make live`. Enable Screen Recording, Accessibility and Input Monitoring. Leave the desktop alone during a run. Physical input can interrupt it.

```sh
make setup .build/fixture-guard
env -u SKYDIVE_API_KEY -u SKYDIVE_API_KEY_ENV \
  SKYDIVE_BASE_URL=http://localhost:8000/v1 \
  SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214 \
  .venv/bin/python -m tests.live_workspace \
  --execute --turns 24 --timeout 120 --seed 17
```

Use `--trace` for actions and window IDs. Without case names all 28 run. To repeat the 15 new tasks, use `--seed 42` and append the following names.

```sh
studio-pick studio-drag studio-hold studio-pattern studio-compose \
desk-pin desk-note desk-inbox desk-sync desk-book desk-match \
file-read file-replace file-edit file-transfer
```

Each case has fresh in-memory task history. The runner loads a new local page or opens a randomly named scratch document under `.build/sample-*`. For transfer the source page starts selected. Window setup is excluded from elapsed time. The harness restricts pointer targets, shortcuts and app selection. It waits for each action to finish before checking the next one, so timing differs from the streaming live agent. The [test-only helper](../tests/FixtureGuard.swift) checks the foreground window identity and uses Accessibility to verify the fixture page and focused field. The harness maps points from each display to the visible page or document area and rejects gestures that cross other windows. Only the runner sees these checks. A legitimate strategy can hit one of these limits. Use a dedicated account for isolation. The runner leaves the test windows and files available for inspection.

### Optional WebKit control

The [headless runner](../tests/headless.py) uses the production agent and the same page definitions, goals, budgets and independent checks. It requires Playwright only for this mode. The commands below keep the optional dependency and its browser in the ignored build directory.

```sh
make .venv/.installed
uv pip install --target .build/suite/pw playwright==1.66.0
export PYTHONPATH="$PWD/.build/suite/pw:$PWD"
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.build/suite/browsers"
.venv/bin/python -m playwright install webkit
export SKYDIVE_BASE_URL=http://localhost:8000/v1
export SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214
env -u SKYDIVE_API_KEY -u SKYDIVE_API_KEY_ENV \
  .venv/bin/python -m tests.headless --seed 17 --turns 24 --timeout 120
```

Only the 24 web cases run. Each gets a fresh WebKit context restricted to its fixture on loopback. There is no desktop capture. The model sees one synthetic display containing the 1280 × 800 page at the usual visual budget. It can inspect a smaller region for detail. Keyboard input goes to WebKit, with text inserted directly. The adapter waits 80 ms before sampling. These differences rule out directly comparing headless scores with native scores or isolating the effect of native input delivery.

For the historical comparison below, the earlier agent was `bb19f05`. The last runner that accepts the Responses backend is in `6b6528e`. Use a matching historical runner and dependencies to reproduce earlier measurements.

## Scoring

One JSON row per trial separates the following signals.

- `reported` means the agent reported completion. Skydive does this by emitting `done RESULT` alone.
- `external` is the independent result from a fresh page report, saved artifact or exact expected answer. The model never receives the grader's state or expected answer. A null result is ungraded.
- `success` requires a completion report and a passing external grade. `false_positive` counts reported completions that failed an available independent check. A correct state followed by a timeout or a blocked shortcut earns only the external check.
- `turns` counts visual decisions, including the completion turn. It excludes planning and summarization calls. `seconds` includes the entire agent run and grading. The 120-second limit applies to the agent run. A lower-level operation may also time out sooner.

The last JSON row reports requested, attempted, skipped and ungraded counts. A case setup error stops further input. The process exits successfully only when every requested case passes both checks.

## Measurements on December 16–17, 2026

The historical CSV uses `review` for completion accepted by the former model reviewer. These measurements predate the switch to visual targeting without label clicks or control maps. All runs used the local agent on Apple silicon with the forwarded `DeepSeek-V4.1-Flash-1214` Responses endpoint, reasoning off, vLLM grammar, a 24-turn cap and a 120-second agent deadline. The [case results](benchmark-results.csv) contain statuses, checks, durations and decision counts. No screenshots or raw model transcripts are included. Each entry is one trial, so small differences and timings are descriptive. The headless runs shared model capacity.

### Native desktop

The first complete baseline (`bb19f05`) passed **21/28**. External checks passed for **24/28**, including three cases where the harness blocked a subsequent shortcut. One incorrect result was accepted. The agent marked the right row but never sorted the list.

| Baseline breakdown | L1 | L2 | L3 | L4 | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| Completed | 5/6 | 9/11 | 5/7 | 2/4 | 21/28 |

The baseline combines the original 13 dashboard and five canvas trials, the six Daybook and three editor trials with the final data generator, and one transfer with Safari initially visible. The CSV also retains the excluded six prototype calendar-suite trials from before the schedule generator was strengthened and one transfer that started with the destination obscuring the source. No per-task best scores were selected.

| Native run | Coverage | Completed | External | False approvals |
| --- | --- | ---: | ---: | ---: |
| `bb19f05` | All 28 | 21/28 | 24/28 | 1 |
| `bb19f05` | Safari subset | 19/24 | 21/24 | 1 |
| `e9d4691` | Same Safari subset | 20/24 | 21/24 | 1 |
| `46bb38d` | First 11 dashboard attempts | 9/11 | 10/11 | 0 |

The intermediate revision added short Accessibility captions, selection offsets, the window's edited flag when available, and a one-observation history of missing labels. Previous review feedback stopped being input to the next review. Dashboard completion increased from 11/13 to 13/13. The new failure on Daybook shows the remaining risk. The model read three calendars correctly but chose an interval that overlapped a busy slot and then approved it.

The intermediate run also passed file reading. TextEdit became unresponsive while saving the replacement task. Its main thread was waiting inside document serialization and the on-disk content was unchanged. The next file setup could not proceed. The harness now requests a fresh TextEdit process per file trial. This isolation change has a mocked launch test and still needs live verification.

The last native retest stopped during case 11 when the desktop locked and the runner lost its page marker. The revised verifier retained a single earlier view across minor edits and completed handoff in five turns instead of twelve. In triage it reached the correct state but exhausted the turn budget checking it. There is no complete native score for this revision.

### Matched WebKit runs

Both versions used Playwright 1.66.0 with WebKit 27.2. The 13 dashboard tasks are fixed. Seed 42 was reserved for a second run of the 11 generated browser tasks after the policy was fixed. Those WebKit runs omitted the native Accessibility metadata used at the time.

| Cases | Agent | Completed | External | False approvals | Decision turns |
| --- | --- | ---: | ---: | ---: | ---: |
| All web, seed 17 | `bb19f05` | 19/24 | 19/24 | 0 | 226 |
| All web, seed 17 | `46bb38d` | 19/24 | 21/24 | 0 | 192 |
| Generated web, seed 42 | `bb19f05` | 9/11 | 9/11 | 0 | 98 |
| Generated web, seed 42 | `46bb38d` | 10/11 | 10/11 | 0 | 61 |

On seed 17 the revised agent gained reorder and triage. It lost two completions despite reaching correct states. The model API failed during drag verification, and the agent spent the remaining turns rechecking the delayed update. An extra diagnostic drag run passed in three turns. Its result is separate in the CSV. Both policies failed the checkbox, copy and layout tasks.

The earlier drag syntax let an image number take the place of a destination coordinate. The revised grammar requires two complete endpoints on the same image. On seed 42 the drag went from a 24-turn failure to a two-turn success. In both layouts the model still struggled to plan a sequence of valid moves through temporary empty cells. In a diagnostic repeat it correctly described the reference, then repeatedly dragged from an empty cell.

Across the 35 paired WebKit trials, correct external outcomes increased from 28 to 31, completions from 28 to 29, and total decision turns fell from 324 to 253. This small sample suggests better execution on some interactions. It gives limited evidence of a general completion gain. A stronger next experiment would measure repeated runs across more layouts and unfamiliar interfaces, separating selection errors, invalid state transitions and failures after a correct result.
