import asyncio
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import AsyncMock

from agent.memory import Memory


async def rotate(memory, summarize):
    return memory.publish(*await memory.prepare_rollover(summarize))


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "session.sqlite"

    def memory(self, task_id="task", goal="Check every page.", budget=512, recent=3):
        m = Memory(self.path, task_id, goal, budget, recent)
        self.addCleanup(m.close)
        return m

    async def test_100_steps_compact_and_resume(self):
        m = self.memory()
        m.note("Use the English labels.")
        m.write("report/rows.csv", "page,status")
        prompts = []

        async def summarize(text):
            prompts.append(text)
            return f"Processed batch {len(prompts)}"

        for step in range(100):
            m.record("receipt", f"page {step:03}: completed and verified")
            rolled = (step + 1) % 20 == 0 and await rotate(m, summarize)
            context = m.context()
            self.assertLessEqual(len(context.encode()), 512 * 3)
            self.assertIn(m.goal, context)
            self.assertIn("Use the English labels.", context)
            self.assertIn("report/rows.csv", context)
            self.assertNotIn("page,status", context)
            for i in range(max(0, step - 2), step + 1):
                receipt = f"page {i:03}: completed and verified"
                self.assertIn(receipt, context)
                if rolled:
                    self.assertNotIn(receipt, prompts[-1])
        self.assertGreater(m.window_index, 1)
        self.assertEqual(m.window_index, len(prompts))
        self.assertIn("Processed batch 1", prompts[1])
        self.assertIn(f"Processed batch {len(prompts)}", context)
        self.assertNotIn("page 000:", context)
        self.assertEqual(len(m.history(3).splitlines()), 3)
        self.assertLess(m.history(3).index("page 097:"), m.history(3).index("page 099:"))
        m_cursor = m.cursor()
        m.close()
        resumed = self.memory()
        self.assertEqual(resumed.context(), context)
        self.assertEqual(resumed.window_index, len(prompts))
        self.assertEqual(resumed.read("report/rows.csv"), "page,status")
        self.assertEqual(resumed.cursor(), m_cursor)
        # Reopen with a larger recall budget to retrieve the raw first event.
        self.assertIn("page 000:", self.memory(budget=4096).history(101))

    def test_task_isolation_and_virtual_files(self):
        a, b = self.memory("first"), self.memory("second")
        a.write("notes/rows", "one")
        a.write("notes/rows", " two", append=True)
        a.note("private fact")
        self.assertEqual(a.read("notes/rows"), "one two")
        self.assertNotIn("notes/rows", b.context())
        self.assertNotIn("private fact", b.history(5))
        with self.assertRaises(FileNotFoundError):
            b.read("notes/rows")
        b.write("notes/rows", "other", append=True)
        a.write("notes/rows", "replaced")
        self.assertEqual(b.read("notes/rows"), "other")
        self.assertEqual(a.read("notes/rows"), "replaced")
        self.assertFalse((self.path.parent / "notes").exists())
        self.assertEqual(a.history(0), "")
        for name in ("", "/etc/file", "a/../b", "a//b", "a\\b", "a\nfile"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                a.write(name, "bad")

    async def test_followups_persist_across_compaction_and_restart(self):
        m = self.memory(goal="Find the invoice.")
        m.write("amount", "42")
        m.record("sent", "click 1 8 15")
        m.instruct("Copy the amount into Notes.")
        self.assertTrue(m.context().startswith("Goal: Copy the amount into Notes.\n"))
        self.assertIn("previous request: Find the invoice.", m.context())
        self.assertIn("click 1 8 15", m.context())
        m.close()

        resumed = self.memory(goal="改用 TextEdit。")
        self.assertEqual(resumed.goal, "改用 TextEdit。")
        self.assertIn("previous request: Copy the amount into Notes.", resumed.history(3))
        self.assertEqual(resumed.read("amount"), "42")
        for index in range(70):
            resumed.record("step", f"processed row {index}")
        summarize = AsyncMock(return_value="Earlier rows processed.")
        self.assertTrue(await rotate(resumed, summarize))
        self.assertTrue(resumed.context().startswith("Goal: 改用 TextEdit。\n"))
        self.assertLessEqual(len(resumed.context().encode()), 512 * 3)
        history = resumed.history(3, before=4)
        self.assertIn("previous request: Find the invoice.", history)
        self.assertIn("previous request: Copy the amount into Notes.", history)
        before = resumed.context()
        resumed.close()
        again = self.memory(goal="改用 TextEdit。")
        self.assertEqual(again.context(), before)
        self.assertNotIn("previous request: 改用 TextEdit。", again.history(1))

    def test_invalid_followup_leaves_goal_and_history_intact(self):
        m = self.memory(budget=160, goal="a" * 96)
        for invalid in ("  ", "a" * 97):
            with self.assertRaises(ValueError):
                m.instruct(invalid)
        self.assertEqual(m.goal, "a" * 96)
        self.assertEqual(m.history(1), "")

    async def test_instruction_arriving_during_summary_discards_stale_result(self):
        m = self.memory()
        for index in range(64):
            m.record("step", f"row {index}")

        async def summarize(text):
            self.memory(goal="Stop at row 64.")
            return "Now continue to row 65."

        self.assertFalse(await rotate(m, summarize))
        self.assertEqual(m.window_index, 0)
        self.assertTrue(m.context().startswith("Goal: Stop at row 64.\n"))
        self.assertNotIn("continue to row 65", m.context())

    def test_history_pages_exclude_cursor_and_other_tasks(self):
        a, b = self.memory("a"), self.memory("b")
        a.record("ok", "first")
        b.record("ok", "unrelated")
        a.record("ok", "second")
        a.record("ok", "third")
        self.assertEqual(a.history(2, 3), "[1] ok: first\n")
        self.assertEqual(a.history(1, 4), "[3] ok: second\n")
        self.assertEqual(a.history(3, 1), "")

    async def test_only_explicit_history_pages_include_event_ids(self):
        m = self.memory(recent=0)
        goal = f"Goal: {m.goal}\n"
        self.assertEqual(m.context(), goal)
        m.record("sent", "click 1 2 3")
        m.record("sent", "press enter")
        self.assertEqual(m.context(), goal + "Past actions are attempts. Verify their effects.\nclick 1 2 3\npress enter\n")
        summarize = AsyncMock(return_value="Done.")
        self.assertTrue(await rotate(m, summarize))
        self.assertIn("\nclick 1 2 3\npress enter\n", summarize.await_args.args[0])
        self.assertEqual(m.context(), goal + "Summary: Done.\n")
        self.assertEqual(m.history(2), "[1] click 1 2 3\n[2] press enter\n")

    async def test_retired_commands_stay_in_sqlite_only(self):
        m = self.memory()
        m.record("sent", "click 1 2 3")
        m.record("seen", "Unverified claim.")
        m.note("Keep this.")
        m.record("sent", "wait 5000")
        m.record("dry-run", "wait 5000")
        m.record("unconfirmed input", "wait 5000")
        m.record("sent", "type wait 500")
        m.close()

        resumed = self.memory(recent=0)
        summarize = AsyncMock(return_value="Done.")
        views = [resumed.context(), resumed.since(0), resumed.since(0, interrupted=True)]
        self.assertTrue(await rotate(resumed, summarize))
        for text in [*views, summarize.await_args.args[0]]:
            self.assertNotIn("Unverified claim.", text)
            self.assertNotIn("wait 5000", text)
        self.assertEqual(resumed.history(3), "[1] click 1 2 3\n[3] note Keep this.\n[7] type wait 500\n")
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT kind, body FROM events WHERE id=2").fetchone(),
                         ("seen", "Unverified claim."))
        self.assertEqual(db.execute("SELECT count(*) FROM events WHERE body='wait 5000'").fetchone(), (3,))

    async def test_rebuilt_commands_use_the_original_dsl_after_resume_and_rollover(self):
        m = self.memory(recent=2)
        events = [
            ("sent", "press home"),
            ("sent", "type   text: with spaces  "),
            ("note", "Page 1"),
            ("inspect", "inspect 1 0 0 20 10"),
            ("recall", "recall 2"),
            ("sent", "press pagedown"),
        ]
        for kind, body in events:
            m.record(kind, body)
        first = "press home\ntype   text: with spaces  \nnote Page 1\ninspect 1 0 0 20 10\n"
        last = "recall 2\npress pagedown\n"
        self.assertIn(first + last, m.since(0, interrupted=True))
        self.assertEqual(m.since(0), "")
        m.close()
        resumed = self.memory(recent=2)
        self.assertIn(first + last, resumed.context())
        summarize = AsyncMock(return_value="Page 1 completed.")
        self.assertTrue(await rotate(resumed, summarize))
        self.assertIn(first, summarize.await_args.args[0])
        self.assertNotIn(last, summarize.await_args.args[0])
        self.assertIn(last, resumed.context())
        self.assertIn("Page 1 completed.", resumed.context())
        self.assertIn("Notes: Page 1", resumed.context())
        self.assertIn("[3] note Page 1\n[4] inspect 1 0 0 20 10\n[5] recall 2", resumed.history(6))

    async def test_fold_loops_and_feedback_before_trimming_or_summarizing(self):
        m = self.memory(budget=160, recent=0)
        m.note("An earlier result.")
        cycle = [("sent", "click 1 2 3"), ("sent", "press tab"), ("inspect", "inspect 1 2 3 4 5"),
                 ("sent", "press escape")]
        for i in range(17):
            for kind, action in cycle:
                m.record(kind, action)
            for _ in range(1 + i % 3):
                m.record("feedback", "Invalid command")
        m.record("retrieved", "Exact answer.")
        m.note("Different result.")
        page = m.history(16)
        self.assertGreater(page.count("click 1 2 3"), 1)
        self.assertGreater(page.count("feedback: Invalid command"), 1)
        context = m.context()
        summarize = AsyncMock(return_value="Awaiting confirmation.")
        self.assertTrue(await rotate(m, summarize))
        summarize.assert_awaited_once()
        for prompt in (context, summarize.await_args.args[0]):
            self.assertLessEqual(len(prompt.encode()), 480)
            self.assertIn("note An earlier result.", prompt)
            self.assertIn("[4 lines ×17]\nclick 1 2 3\npress tab\ninspect 1 2 3 4 5\npress escape", prompt)
            self.assertEqual(prompt.count("feedback: Invalid command"), 1)
            self.assertIn("retrieved: Exact answer.\nnote Different result.", prompt)
        self.assertEqual(m.history(16), page)
        self.assertNotIn("click", m.context())

    def test_repetition_preserves_tool_results_and_distinct_long_commands(self):
        m = self.memory(budget=192)
        for end in ("one", "two"):
            m.record("sent", "type " + "x" * 150 + end)
        for _ in range(2):
            m.record("retrieved", "Identical results.")
        context = m.context()
        self.assertEqual(context.count("type "), 2)
        self.assertEqual(context.count("retrieved: Identical results."), 2)
        self.assertNotIn("×", context)

    def test_live_updates_omit_commands_but_include_new_feedback_and_results(self):
        m = self.memory()
        m.record("feedback", "old")
        cursor = m.cursor()
        for kind, body in (("sent", "press enter"), ("note", "already in stream"),
                           ("inspect", "inspect 1 0 0 20 10"), ("recall", "recall 2"),
                           ("virtual file", "write log"), ("dry-run", "click 1 2 3")):
            m.record(kind, body)
        self.assertEqual(m.since(cursor), "")
        m.record("retrieved", "stored answer")
        m.record("feedback", "invalid command")
        m.record("interrupted", "locked")
        self.assertEqual(m.since(cursor),
                         "retrieved: stored answer\nfeedback: invalid command\ninterrupted: locked\n")
        self.assertIn("note already in stream", m.context())

    def test_goal_must_fit_without_truncation(self):
        self.assertIn("字" * 25, self.memory(goal="字" * 25, budget=128).context())
        with self.assertRaisesRegex(ValueError, "Shorten it or increase"):
            self.memory("other", goal="字" * 26, budget=128)

    async def test_short_receipts_stay_visible_until_summarized(self):
        m = self.memory(budget=12000, recent=16)
        summarize = AsyncMock(return_value="Checkpoints 0 through 47")
        for index in range(63):
            m.record("ok", f"item #{index:02}")
        self.assertIn("item #00", m.context())
        m.record("ok", "item #63")
        self.assertTrue(await rotate(m, summarize))
        prompt = summarize.await_args.args[0]
        for index in range(64):
            item = f"item #{index:02}"
            self.assertIn(item, prompt if index < 48 else m.context())
        self.assertIn("Checkpoints 0 through 47", m.context())
        self.assertNotIn("item #00", m.context())
        self.assertIn("item #00", m.history(64))

    async def test_compaction_is_scoped_to_one_task(self):
        for bad in ("", " ", "task\nother"):
            with self.subTest(task_id=bad), self.assertRaises(ValueError):
                self.memory(bad)
        first, second = self.memory("a"), self.memory("b")
        for index in range(30):
            first.record("result", f"{index} first task succeeded" * 3)
            second.record("result", f"{index} confidential")
        summarize = AsyncMock(return_value="A only")
        self.assertTrue(await rotate(first, summarize))
        self.assertNotIn("confidential", first.context())
        for call in summarize.await_args_list:
            self.assertNotIn("confidential", call.args[0])
        self.assertEqual(second.window_index, 0)
        self.assertNotIn("A only", second.context())

    async def test_bounded_oversized_input_and_output(self):
        m = self.memory(budget=256)
        big = "数据🥝" * 20000
        for i in range(10):
            m.record("action", f"{i} {big}")
        m.write("big", big)
        self.assertEqual(m.read("big"), big)
        self.assertLessEqual(len(m.context().encode()), 768)
        summarize = AsyncMock(return_value=big)
        self.assertTrue(await rotate(m, summarize))
        for call in summarize.await_args_list:
            self.assertLessEqual(len(call.args[0].encode()), 768)
        self.assertLessEqual(len(m.context().encode()), 768)
        self.assertLessEqual(len(m.history(999999).encode()), 768)
        self.assertIn("9 数据", m.context())
        with sqlite3.connect(self.path) as db:
            self.addCleanup(db.close)
            self.assertEqual(db.execute("SELECT body FROM events ORDER BY id LIMIT 1").fetchone()[0], "0 " + big)

    async def test_programming_errors_do_not_silently_compact_history(self):
        memory = self.memory("error")
        for _ in range(64):
            memory.record("action", "Checked")
        with self.assertRaises(TypeError):
            await rotate(memory, AsyncMock(side_effect=TypeError("bug")))
        self.assertEqual(memory.window_index, 0)

    async def test_failed_or_blank_summaries_keep_goal_and_recent_receipts(self):
        for name, summarize in [
            ("offline", AsyncMock(side_effect=RuntimeError("private exception"))),
            ("blank", AsyncMock(return_value="  ")),
        ]:
            m = self.memory(name, recent=2)
            for i in range(20):
                m.record("action", f"operation {i} " + "x" * 40)
            self.assertTrue(await rotate(m, summarize))
            self.assertIn("Summary", m.context())
            self.assertIn(m.goal, m.context())
            self.assertIn("operation 19 ", m.context())
            self.assertNotIn("private exception", m.context())
            self.assertEqual(m.window_index, 1)

    async def test_cancellation_and_events_during_inference(self):
        m = self.memory()
        for i in range(20):
            m.record("receipt", f"row {i} " + "-" * 42)
        before = m.context()
        with self.assertRaises(asyncio.CancelledError):
            await rotate(m, AsyncMock(side_effect=asyncio.CancelledError))
        self.assertEqual(m.context(), before)
        self.assertEqual(m.window_index, 0)

        async def summarize(text):
            self.assertNotIn("new receipt", text)
            self.memory().record("receipt", "new receipt")
            return "progress"

        self.assertTrue(await rotate(m, summarize))
        self.assertIn("new receipt", m.context())
        self.assertEqual(m.window_index, 1)
