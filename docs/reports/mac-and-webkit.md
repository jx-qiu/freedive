# Mac and WebKit results

[All benchmarks](../benchmarks.md) · [Scoring](../benchmarks.md#read-the-scores) · [Trial data](benchmark-results.csv)

These tests ran on December 16–17, 2026. Runs used Apple silicon, a forwarded `DeepSeek-V4.1-Flash-1214` Responses endpoint with reasoning off, constrained generation, 24 turns and 120 seconds per task. In this CSV `review` records the old reviewer’s decision. Completion required both approval and a passing external check.

| Mac revision | Cases | Completed | External check passed | False approvals |
| --- | --- | ---: | ---: | ---: |
| `bb19f05` | Full suite | 21/28 | 24/28 | 1 |
| `bb19f05` | Safari subset | 19/24 | 21/24 | 1 |
| `e9d4691` | Safari subset | 20/24 | 21/24 | 1 |
| `46bb38d` | First 11 dashboard attempts | 9/11 | 10/11 | 0 |

In the full run, three cases reached the correct state before a blocked shortcut ended the trial. The false approval was an unsorted queue. The CSV retains six earlier calendar trials and one transfer with an obscured source as separate exclusions. Later native runs stopped early after TextEdit stalled during a save and, in a separate run, the desktop locked.

| Offscreen cases | Revision | Completed | External check passed | Turns |
| --- | --- | ---: | ---: | ---: |
| All web, seed 17 | `bb19f05` | 19/24 | 19/24 | 226 |
| All web, seed 17 | `46bb38d` | 19/24 | 21/24 | 192 |
| Generated web, seed 42 | `bb19f05` | 9/11 | 9/11 | 98 |
| Generated web, seed 42 | `46bb38d` | 10/11 | 10/11 | 61 |

Both revisions used Playwright 1.66.0 and WebKit 27.2. Across the 35 pairs, completions rose from 28 to 29 and turns fell from 324 to 253. Neither revision had a false approval. A failed API request and a turn limit cost the revised agent two completions after it had already reached the correct state. Diagnostic repeats in the CSV are excluded. Shared server capacity and single trials limit timing comparisons.

The suite borrows ideas from [ScreenSpot-Pro](https://arxiv.org/abs/2504.07981), [WebArena and VisualWebArena](https://webarena.dev/), [OSWorld](https://os-world.github.io/), [AndroidWorld](https://google-research.github.io/android_world/) and [OSWorld 2.0](https://osworld-v2.xlang.ai/). None of those public benchmarks ran here. The local suite covers three synthetic sites and one editor. It gives little evidence about unfamiliar websites, long tasks, professional apps or general desktop reliability.
