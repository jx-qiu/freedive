"""Offline checks for durable edits and read-only answers."""

from unittest import TestCase

from tests.file_tasks import LEVELS, scenario
from tests.workspace import TASKS


class FileTests(TestCase):
    def test_seeded_tasks_reproduce_without_spoiling_answers(self):
        self.assertEqual(set(LEVELS.values()), {1, 2, 3, 4})
        for name in LEVELS:
            prompt, initial, _ = scenario(name, 42, "test.txt")
            self.assertIn("test.txt", prompt)
            self.assertEqual((prompt, initial), scenario(name, 42, "test.txt")[:2])
            self.assertNotEqual((prompt, initial), scenario(name, 43, "test.txt")[:2])
        with self.assertRaises(KeyError):
            scenario("unknown", 1, "test.txt")

    def test_read_requires_exact_answer_and_untouched_file(self):
        prompt, initial, grade = scenario("file-read", 5, "test.txt")
        reference = initial.splitlines()[0].split()[-1]
        self.assertNotIn(reference, prompt)
        self.assertTrue(grade(initial.encode(), reference, None))
        self.assertFalse(grade(initial.encode(), reference[3:], None))
        self.assertFalse(grade(initial.encode(), "Reference " + reference, None))
        self.assertFalse(grade(b"", reference, None))

    def test_edits_require_saved_bytes_including_surrounding_text(self):
        for name in ("file-replace", "file-edit"):
            prompt, initial, grade = scenario(name, 6, "test.txt")
            text = prompt.split('"')[1]
            lines = initial.splitlines()
            expected = text if name == "file-replace" else f"{lines[0]}\n{text}\n{lines[2]}"
            for suffix in ("", "\n", "\r\n"):
                self.assertTrue(grade((expected + suffix).encode(), "", None))
            for wrong in (initial, "", expected + " ", expected + "\n\n", expected + initial):
                self.assertFalse(grade(wrong.encode(), expected, None))
            if name == "file-edit":
                self.assertFalse(grade(text.encode(), "Saved", None))

    def test_transfer_requires_both_values_and_preserves_source(self):
        page = dict(tasks=TASKS, focus=False, handoff=None)
        for seed, task in enumerate(TASKS):
            prompt, initial, grade = scenario("file-transfer", seed, "test.txt")
            self.assertIn(task["name"], prompt)
            self.assertNotIn(task["owner"], prompt + initial)
            expected = f'{task["owner"]} | ${task["budget"]}'
            saved = expected.encode()
            self.assertTrue(grade(saved, "", page))
            for wrong in (initial, task["owner"], expected + "0"):
                self.assertFalse(grade(wrong.encode(), expected, page))
            for changed in (None, {}, page | dict(tasks=TASKS[1:]), page | dict(focus=True),
                            page | dict(handoff={"message": "unrelated"})):
                self.assertFalse(grade(saved, "", changed))
