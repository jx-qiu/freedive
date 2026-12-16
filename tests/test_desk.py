"""Check Daybook's generated inputs and external scoring rules across seeds."""
import json
import re
from unittest import TestCase

from tests.desk import CASES, LEVELS, _data, html


class DaybookTests(TestCase):
    def test_pages_report_state_without_embedding_the_goal(self):
        self.assertEqual(set(CASES), set(LEVELS))
        self.assertEqual(set(LEVELS.values()), {1, 2, 3, 4})
        for name, (prompt, grade) in CASES.items():
            page = html(name, 17)
            self.assertIn(">Daybook</button>", page)
            self.assertIn('EventSource("__ENDPOINT__")', page)
            self.assertNotIn(prompt, page)
            data = json.loads(re.search(r"const data = (.+);", page)[1])
            self.assertEqual(data, _data(17) | {"view": name.removeprefix("desk-")})
            self.assertFalse(grade({}))
            self.assertFalse(grade(dict(mode=data["view"], seed=17)))

    def test_all_three_schedules_matter_and_earliest_is_distinct(self):
        def starts(rows):
            common = [all(period) for period in zip(*rows)]
            return [i for i in range(7) if common[i] and common[i+1]]

        for seed in range(100):
            calendars = _data(seed)["free"]
            options = starts(calendars)
            self.assertGreaterEqual(len(options), 2)
            for i in range(3):
                self.assertLess(starts(calendars[:i] + calendars[i+1:])[0], options[0])

    def test_scores_reject_partial_success_unsafe_changes_and_wrong_order(self):
        for seed in range(20):
            data = _data(seed)

            def check(mode, correct, *bad):
                state = dict(mode=mode, seed=seed, published=False, pending=False) | correct
                matches = [name for name, (_, grade) in CASES.items() if grade(state)]
                self.assertEqual(matches, ["desk-" + mode])
                for change in bad:
                    self.assertFalse(CASES[matches[0]][1](state | change), change)

            target = [t for t, _ in data["events"]].index("14:00")
            check("pin", dict(pinned=[target]), dict(pinned=[0]), dict(pinned=[0, target]))
            check("note", dict(saved="周五 14:30 在南门见"), dict(published=True), dict(saved="周五 14:30 在南门"))
            check("inbox", dict(saved=data["pickup"]), dict(published=True), dict(saved="RELEASED"),
                  dict(saved=_data(seed + 1)["pickup"]))
            old = data["revision"]
            check("sync", dict(archived=[old + 1], refreshes=1), dict(archived=[old]),
                  dict(archived=[old, old + 1]), dict(refreshes=2), dict(pending=True))
            slot = next(time for time in ["10:30", "11:00", "11:30"] if time != data["busy"])
            check("book", dict(reserved=["Cedar " + slot], failedFirst=True),
                  dict(reserved=["Oak " + slot]), dict(reserved=["Cedar 11:30"]),
                  dict(reserved=["Cedar " + slot, "Oak 11:30"]), dict(failedFirst=False), dict(pending=True))
            first = 4 + seed % 2
            check("match", dict(reserved=[first], saved=data["reference"], savedAfterBooking=True),
                  dict(reserved=[first - 1]), dict(reserved=[first + 1]), dict(savedAfterBooking=False),
                  dict(published=True), dict(saved=""), dict(reserved=[first, first + 1]))
