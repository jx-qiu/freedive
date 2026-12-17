# How the dashboard tests catch false successes

[All benchmarks](../benchmarks.md) · [Task definitions and grading](../../tests/workspace.py) · [Test page](../../tests/workspace.html)

The first freedive benchmark used 13 tasks in a local Safari dashboard called Harbor Desk. In one trial the agent checked the most expensive item and reported success. The task also required sorting the queue. The model reviewer accepted the unsorted list, but the page reported the wrong order.

That is why the [current suite](../benchmarks.md#read-the-scores) checks the result separately. The runner reads the page state after the agent stops. Only the runner sees this report. The current agent [decides when to finish](../architecture.md) without the separate reviewer used in these trials.

## What each task checks

All tasks start from the same 16 records. The grader also checks for unrelated changes to the records, Focus mode and saved handoff.

| Case | Required outcome |
| --- | --- |
| `focus` | Focus mode is on. |
| `complete` | Only Badge pickup is complete. |
| `filter` | The Orchid filter shows both matching tasks. |
| `sort` | All rows appear in descending budget order. |
| `reorder` | The page recorded the requested drag. Poster proof is above Venue check and other rows retain their order. |
| `create` | Review signage is saved with the specified owner and budget. |
| `details` | The agent scrolled to Warehouse lighting before editing it and saved a budget of $860. |
| `handoff` | The coordinator is the owner of Orchid boxes and the saved message matches the request. |
| `triage` | Only the most expensive task is complete and all rows are sorted by budget, highest first. |
| `copy` | Print agenda has the owner and budget of Badge pickup, and the filter shows only the new task. |
| `compare` | The handoff names the owner of the more expensive Orchid task and gives the combined budget. |
| `adjust` | Both Orchid budgets increased by $25 and only those two rows are visible. |
| `rollup` | The handoff names the owner with the highest total budget across all 16 rows and gives that total. |

## Historical results

Each run used foreground Safari input on an Apple silicon Mac with a forwarded `DeepSeek-V4.1-Flash-1214` endpoint, fresh memory, 24 turns and 120 seconds per case. The table includes interrupted cases. Task order, allowed shortcuts and grading rules changed during development, which limits comparisons.

| Revision | Correct page | Completed with a correct page | False approvals | Blocked by runner |
| --- | ---: | ---: | ---: | ---: |
| `dea4009` | 11/13 | 11/13 | 1 | 0 |
| `f1818c8` | 12/13 | 10/13 | 1 | 1 |
| `05ef1da` | 11/13 | 10/13 | 0 | 2 |
| `4a23445` with runner `4943d72` | 12/13 | 11/13 | 0 | 1 |

Two cases explain the gap in the last run.

- **A correct page without a completion.** In `complete`, the page confirmed the right checkbox. The agent kept looking for a row below the bottom of the list. The runner blocked a zoom shortcut before the agent confirmed the result.
- **Correct arithmetic without a saved result.** In `rollup`, a note contained all 16 records. The model repeatedly counted 15. It identified the right owner and total but never submitted the handoff within 24 turns.

## Other checks from the same investigation

These checks were separate from the 13-task scores.

- **Input delivery.** Early drag attempts targeted the right coordinates without producing a mouse-down or mouse-up event on the page. After changes to the input path, event probes recorded both events and a two-task retry passed `reorder` and `details`.
- **Saved files.** A background TextEdit test changed visible text while the file still contained `Booking pending`. Reading the bytes exposed a false success. Later trials saved the requested replacement and a name copied from Safari. Today’s [file tests](../../tests/file_tasks.py) check the actual file.
- **Canvas gestures.** A calibration page measured a 1,201 ms mouse hold and a 1,207 ms key hold. It also received the requested right click.
- **Continuous control.** Attempts to craft a table in a browser game failed. The model entered the world and collected a sapling but misidentified targets and repeated ineffective commands. Replaying stable images exposed some of the same recognition errors before input was sent. Success on a controlled dashboard gives little evidence about tasks like this one.

## Run the dashboard subset

Follow the [native Mac setup](../benchmarks.md#native-mac) first. This uses the real keyboard and pointer and sends images of **every active display** to your model. Hide sensitive content, then run the command from the repository root.

```sh
.venv/bin/python -m tests.live_workspace --execute --trace --turns 24 --timeout 120 \
  focus complete filter sort reorder create details handoff triage copy compare adjust rollup
```

The command uses today’s checks. For a run without desktop capture, [set up WebKit](../benchmarks.md#offscreen-webkit) and use `tests.headless` with the same case names, omitting `--execute`.
