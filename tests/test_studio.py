"""Offline checks for the canvas task generator and its outcome rules."""

import json
import re
from unittest import TestCase

from tests.studio import CASES, LEVELS, PIECES, html, layout


class StudioTests(TestCase):
    def test_seeded_layout_and_reference_have_no_impossible_tasks(self):
        self.assertEqual(set(LEVELS), set(CASES))
        self.assertEqual(set(LEVELS.values()), {1, 2, 3, 4})
        self.assertNotEqual(layout(0), layout(1))
        for seed in range(100):
            grid, reference = layout(seed)
            self.assertCountEqual(filter(None, grid), PIECES)
            self.assertCountEqual(reference, grid)
            self.assertEqual(sum(a != b for a, b in zip(grid, reference)), 3)
            self.assertEqual(grid.count(None), 4)
            self.assertEqual([i for i, p in enumerate(grid) if not p],
                             [i for i, p in enumerate(reference) if not p])
            anchor = grid.index("green circle")
            self.assertNotEqual(anchor % 4, 0)
            self.assertIsNone(grid[anchor - 1])

    def test_page_contains_board_but_no_goal_or_oracle(self):
        for name, (prompt, check) in CASES.items():
            page = html(name, 17)
            self.assertIn('>Studio</button>', page)
            self.assertIn('EventSource("__ENDPOINT__")', page)
            self.assertNotIn(prompt, page)
            config = json.loads(re.search(r"const config = (.+);", page)[1])
            self.assertEqual(config["grid"], layout(17)[0])
            self.assertFalse(check({}))
            self.assertFalse(check(config))

    def test_correct_and_nearly_correct_results_across_layouts(self):
        for seed in range(20):
            grid, reference = layout(seed)
            drop = grid.copy()
            drop[grid.index("blue triangle")] = None
            drop[grid.index("green circle") - 1] = "blue triangle"
            wrong = grid.copy()
            wrong[grid.index("blue triangle")] = None
            other_cell = next(i for i, p in enumerate(grid) if not p and not drop[i])
            wrong[other_cell] = "blue triangle"
            pattern = [p for p in grid if p in {"red diamond", "red circle", "purple diamond"}]

            def check(mode, correct, *errors):
                state = dict(mode=mode, seed=seed, grid=grid) | correct
                matches = [name for name, (_, grade) in CASES.items() if grade(state)]
                self.assertEqual(matches, ["studio-" + mode])
                for error in errors:
                    self.assertFalse(CASES[matches[0]][1](state | error))

            check("pick", dict(selection=["red diamond"]), dict(selection=["purple diamond"]))
            check("drag", dict(grid=drop), dict(grid=wrong))
            check("hold", dict(held="green square", ms=1200), dict(ms=999), dict(ms=1601), dict(held="green circle"))
            check("pattern", dict(selection=pattern), dict(selection=pattern[:-1]),
                  dict(selection=pattern[::-1]), dict(selection=pattern+["purple diamond"]))
            check("compose", dict(grid=reference, preview=False), dict(preview=True), dict(grid=grid))
