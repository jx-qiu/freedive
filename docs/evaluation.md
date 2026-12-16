# Historical dashboard evaluation

See the [current benchmark](benchmarks.md) for the 28-task suite and latest results. This page records earlier evaluations on the original 13 dashboard tasks. The command below selects that subset under today's stricter checks.

The [task definitions and scoring rules](../tests/workspace.py) run against a [local dashboard](../tests/workspace.html) in a new Safari window. The browser reports its state to a temporary server on loopback. Only the test runner receives that state. The agent sees its normal desktop and keyboard window, with the same instructions it uses for other tasks.

## Reproduce

Run from the project root with the forwarded vision model available. The following command sends real display and window images to the configured endpoint. A localhost forward may lead to a remote machine. Hide sensitive content first and leave the test window alone. The test can activate Safari for gestures.

```sh
make setup
env -u SKYDIVE_API_KEY -u SKYDIVE_API_KEY_ENV \
  SKYDIVE_BASE_URL=http://localhost:8000/v1/responses \
  SKYDIVE_MODEL=DeepSeek-V4.1-Flash-1214 SKYDIVE_REASONING=none \
  SKYDIVE_FOREGROUND=1 .venv/bin/python -m tests.live_workspace --execute --turns 24 --trace \
  focus complete filter sort reorder create details handoff triage copy compare adjust rollup
```

Replace the case list to run a subset. Omit `SKYDIVE_FOREGROUND=1` to test background behavior. The runner leaves its new window open. It rejects pointer input outside the captured test window, checks for dashboard controls and restricts keyboard input. These checks limit the test and can stop a task that would otherwise continue. They are not a sandbox. The normal agent has no dashboard-specific checks.

Each case starts on a fresh page with Safari already selected, independent in-memory task history and a default 120-second deadline. Navigation to the test page is setup. The runner checks results using a fresh report from the page after the agent stops.

- `review` means the agent reported success and its model review accepted the result.
- `external` means the page state matches the grading rule. A missing report is ungraded.
- `false_positive` means the agent accepted an incorrect result.
- The command exits successfully only if every requested case passes both checks.

## Tasks and evidence

| Case | Independent check |
| --- | --- |
| focus | Focus mode is on and task records are unchanged. |
| complete | Only Badge pickup is marked complete. |
| filter | Both Orchid matches are shown with the requested filter. |
| sort | All rows are in descending budget order. |
| reorder | Poster proof moved above Venue check and other rows kept their order. |
| create | Review signage was saved with the requested owner and budget. |
| details | Warehouse lighting was opened after scrolling into view and its budget was saved as $860. |
| handoff | The saved coordinator matches the owner of Orchid boxes and the message matches the request. |
| triage | Only the largest expense is complete and all rows are sorted by budget. |
| copy | A new task matches another task's owner and budget and the final filter shows only the new task. |
| compare | The handoff names the owner of the more expensive match and includes both budgets' sum. |
| adjust | Both matching budgets increased by $25, no other records changed and only the two matches are visible. |
| rollup | The coordinator has the largest aggregate budget and the message gives the correct total for that person. |

## Measurements

These results describe the revisions listed below. Since those runs, the agent has dropped the text-focused recovery advice, generalized window sampling after input and changed how it selects an earlier view for review. The current policy is described in the [agent design](../README.md#agent-design).

On an Apple silicon Mac with Safari and the forwarded DeepSeek-V4.1-Flash-1214 endpoint, the starting Python agent from `6c5cfd8` passed 3 of the first 8 state checks in a diagnostic run capped at 10 turns each. It passed filter, sort and create. The model accepted an unsuccessful reorder. The baseline used a development native client and an earlier version of the harness. Later runs used stricter grading and a higher turn limit, so the difference is descriptive.

The first control and input changes brought that diagnostic run to 5 of 8. Retaining a brief observation brought it to 6 of 8, including the handoff across screens. Separate event probes showed that correctly targeted drags produced no pointer-down or pointer-up events in the page, and that a selected field could ignore an Accessibility replacement. After the input fixes, the page recorded a down/up pair at the intended positions and a change from 950 to 860. A subsequent two-case model run passed both reorder and details. These focused runs are separate from the full suite below.

The first ten-case suite passed 9 of 10 checks. The agent aimed left of the drag handle twice and the harness blocked a subsequent long press. The harness now permits left-button holds in the test window. The agent also receives the centers of single graphical symbols exposed by Accessibility, including icons that have no button role. On the next run the agent aimed at the visible handle on its first try.

With foreground input enabled at `e3b5c61`, the first ten cases passed both review and external checks in one run with an 18-turn cap. The model used 2, 2, 3, 3, 2, 17, 8, 5, 4 and 7 action turns respectively. It repeatedly reopened the newly created task to verify it. These counts include the final decision and exclude planning and review calls.

Three additional prompts ran separately with 24 turns available. The comparison, two-record adjustment and 16-record total passed both checks in 5, 12 and 7 turns. No incorrect completion was accepted in these two dashboard runs. The later planning prompt change clarified the Mac controls available to the model.

### Combined runs and verification

The next run of all 13 prompts with a 24-turn limit passed 11 external checks. During triage the agent checked the correct record but never activated the requested sort. The reviewer accepted the result. During rollup the agent kept scrolling between the same two views and reached the turn limit.

To isolate the first failure, I presented the same completion claim with two different real window states. The previous reviewer replied `OK` to both. Requiring a short evidence report before approval caught the unsorted state. The revised reviewer also requested evidence for the records below the fold in the sorted state. During a live retry, the agent scrolled to show those records and passed both checks in six turns.

The rollup retry exposed a separate source of information loss. The model had listed the data in view, but the agent only retained the first 180 characters of each report. It also treated different reports with the same opening as identical. The agent now keeps the whole report within the existing memory budget. The same compaction and history limits apply.

The next run started with rollup. The model retained all 16 records, calculated the correct total and saved the right handoff in ten turns. The stricter reviewer then exposed a problem in reorder. It kept requesting the unseen part of the queue even after the model had scrolled to both ends. The queue order was correct, but the agent hit 24 turns without accepting completion. When the last input scrolled the keyboard window, the reviewer now gets one preceding view of the same window alongside the two current images. The next physical action replaces or clears this evidence. Ordinary action prompts still have at most two images.

That run passed 12 state checks, with 10 tasks also finishing successfully. In addition to reorder, the test runner blocked a reload shortcut after Badge pickup was correctly checked. Triage was the one false success. The model described an increase from $120 to $740 as descending and approved the unsorted list.

In the next test, the model saw 15 of 16 rows after scrolling to the bottom and kept scrolling down to find the missing row. It was above the viewport. The client now supplies the position reported by macOS for accessible scroll areas. The test runner also permits Command with Up, Down, Home or End within the test window. These keys already worked in the agent. The final grading rules check visible order after the drag and reject unrelated changes to Focus or Handoff during the two-record edit.

The table counts all 13-case runs, including aborted cases. Each row used fresh task memory, real Safari input, foreground mode, a 24-turn cap and a 120-second per-case deadline. The order, grading rules and allowed test shortcuts changed during development. This limits comparisons between revisions.

| Agent revision | Correct page state | Finished with correct state | Incorrectly accepted | Restricted by test runner |
| --- | ---: | ---: | ---: | ---: |
| `dea4009` | 11 | 11 | 1 | 0 |
| `f1818c8` | 12 | 10 | 1 | 1 |
| `05ef1da` | 11 | 10 | 0 | 2 |
| `4a23445` with runner `4943d72` | 12 | 11 | 0 | 1 |

The last run used the default order above. Turn counts were 3, 11, 3, 5, 2, 6, 6, 5, 4, 7, 7, 9 and 24. Two cases remained incomplete.

- **Complete.** The page confirmed exactly the right checkbox was set. The window metadata reported the bottom of the list, yet the model kept describing a missing record below the viewport and scrolling down. The runner blocked Command-Minus when the model tried to zoom out. The model never confirmed completion.
- **Rollup.** The second note contained all 16 correct task names, owners and amounts, verified against the original records. The model repeatedly said there were only 15. It identified the correct owner and total but failed to submit them before the 24-turn limit.

No review used three images in this run. The three-image review path was checked separately with synthetic frames, including a live three-image request to the endpoint. The improved score on triage does not establish that the extra image caused the improvement.

### Separate Mac application checks

Two prompted tasks used fresh, already-opened text documents containing `Booking pending`. The temporary filename changed between trials.

1. “In TextEdit, replace the entire contents of `[file]` with 'Room booking confirmed' and save the file.”
2. “Find who owns 'Venue check' in the Harbor Desk work queue in Safari. In TextEdit, replace the entire contents of `[file]` with just that person's full name and save the file.”

The test read the actual files back. Background input initially produced an erroneous success report because the on-screen text changed while the file still held its old contents. The app's Save action was disabled while inactive. Both checks passed in unattended mode in two and three turns respectively. The saved contents were `Room booking confirmed` and `Mira Patel`.

An additional scratch test used a canvas with instructions drawn into its pixels. The first attempt stopped because the test harness accepted only window-image input and the model chose the full display. With hit testing restricted to the owned test window on either image, the agent completed the calibration in four turns. The page measured 1,201 ms of mouse hold and 1,207 ms of key hold, then received a right click and confirmed the locked state.

### Browser game stress test

The user requested a first crafting table at [mcjs.link](https://mcjs.link). **The task was incomplete.** These were multiple attempts in a separate Safari window. Some mirrors failed to load and later attempts resumed from a loaded WebAssembly tab. The model reached the menu, created a single-player world and entered play. It broke foliage, collected a sapling and opened the inventory. The camera visibly rotated after relative movement.

The model repeatedly aimed just above a menu button, then eventually clicked inside it. The client now supplies bounded text positions from local OCR when the target stays largely unchanged. These positions help with custom-drawn labels, but the model still chooses the action. In the world, the model described a nearby tree and held the button with the crosshair over foliage or empty space. It sometimes described the occupied slot as empty. A later 50-turn attempt recognized the sapling in the inventory but kept pressing Escape without a visible change. It never verified a crafting table or reported success.

I replayed the inventory image without desktop input or task history. Asked directly to read the banner, DeepSeek identified the E key and the sapling. Presented with the same image and the original task using the agent's action prompt, it chose `press escape`. On a second image it identified empty sky beneath the crosshair as foliage. These errors can occur before any input is dispatched.

The dashboard and calibration checks establish that the tested input paths work in those settings. The game remains sensitive to pointer capture, key handling and the delay between turns. The observed targeting and state-tracking errors persisted even on stable frames. The production prompts contain no task names, site instructions, recipes or dashboard-specific actions.

### Scope

These tests cover a limited set of workflows on one machine. The dashboard has synthetic data, known starting conditions and accessible labels. A single pass does not establish reliability across apps, displays or model deployments.
