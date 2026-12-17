"""Exercise the planning loop with local JPEGs and scripted stream chunks."""

import asyncio
from contextlib import closing
from io import BytesIO
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

from agent.loop import Agent, Assistance, PLAN, REVIEW, SUMMARY, SYSTEM
from agent.memory import Memory
from agent.persistent import SessionModel
from agent.vision import Frame, Screen


def jpeg(color="white", patch=None):
    image = Image.new("RGB", (320, 200), color)
    if patch:
        image.paste("black", patch)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=95)
    return buf.getvalue()


class Model(SessionModel):
    """A script entry can also change the screen or raise a transport error."""

    usage = {}
    diagnostics = {}
    used = 0
    limit = 100
    slots = 1
    watermark = .8

    def window(self):
        return self

    async def resume(self):
        return True

    async def aclose(self):
        self.used = 0

    def __init__(self, *turns, plan="", reviews=()):
        self.turns = iter(turns)
        self.plan = plan
        self.reviews = iter(reviews)
        self.checks = []
        self.requests = []
        self.closed = 0

    async def stream(self, system, prompt, images=(), *, prefix, identities=()):
        prompt = prefix + prompt
        if system in (PLAN, REVIEW):
            self.checks.append((system, prompt, images))
            yield self.plan if system == PLAN else next(self.reviews, "The result is visible.\nOK")
            return
        self.requests.append((system, prompt, images))
        chunks = next(self.turns, None)
        if chunks is None:
            raise AssertionError("Unexpected model call")
        try:
            for part in chunks:
                if isinstance(part, Exception):
                    raise part
                if callable(part):
                    part()
                else:
                    yield part
        finally:
            self.closed += 1


class LoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.memory = Memory(":memory:", "job", "Review the list.", recent=1)
        self.addCleanup(self.memory.close)
        self.screen = Screen()
        self.screen.dispatch = AsyncMock(return_value=None)
        self.screen.dry_run = False
        self.screen.push(1, jpeg())

    def agent(self, model, turns=3):
        return Agent(self.screen, model, self.memory, max_turns=turns, log=lambda _: None)

    async def test_reject_prose_without_executing_embedded_command_and_recover(self):
        model = Model(["Here is my plan.\n", "click 1 10 20\n"], ["inspect 1 10 20 80 50"], ["done Reviewed"])
        self.assertEqual(await self.agent(model).run(), "Reviewed")
        self.screen.dispatch.assert_not_awaited()
        first, retry, detail = (req[1] for req in model.requests)
        self.assertIn("Output command lines only", first)
        self.assertIn("Expected a command line", retry)
        self.assertNotIn("Here is my plan", retry)
        self.assertIn("Image 2: detail of display", detail)
        for system, prompt, _ in model.requests:
            self.assertNotIn("ask the user to uncover", " ".join(system.split()).lower())
            self.assertNotIn("stop", prompt)

    async def test_model_can_still_request_user_only_input(self):
        model = Model(["stop Sign in to continue\n", "click 1 10 20\n"])
        agent = self.agent(model)
        self.assertEqual(await agent.run(), Assistance("Sign in to continue"))
        self.assertEqual(agent.metrics[0]["status"], "paused")
        self.assertNotIn("error", agent.metrics[0])
        self.assertFalse(model.checks)
        self.assertIn("blocked: Sign in to continue", self.memory.history(1))
        self.screen.dispatch.assert_not_awaited()
        self.assertEqual(len(model.requests), 1)

    async def test_search_batch_uses_generic_instructions_and_checks_the_result(self):
        self.memory.instruct("Find Maya in the directory.")
        model = Model(["press cmd+a\nty", "pe Maya\npress enter"], ["done Maya Reed"])
        self.assertEqual(await self.agent(model).run(), "Maya Reed")
        self.assertEqual([call.args[0].line for call in self.screen.dispatch.await_args_list],
                         ["press cmd+a", "type Maya", "press enter"])
        system, prompt, _ = model.requests[0]
        instructions = " ".join(" ".join((system, prompt, PLAN, REVIEW, SUMMARY)).lower().split())
        for hint in ("nano", "pico", "terminal", "compile", "python", "hello world", "exactly one",
                     "browser", "safari", "google", "search ", "follow n", "page.links",
                     "write and run code", "interactive programs", "initial app to select",
                     "standard shortcuts", "both name and purpose", "intended use",
                     "next action in this app", "prefer click", "click 2", "click only visible controls",
                     "measured text centers", "do not require simultaneous visibility",
                     "work queue", "handoff", "mcjs", "minecraft", "crafting table"):
            self.assertNotIn(hint, instructions)
        self.assertIn("sent: press enter", model.requests[1][1])

    async def test_quoted_key_feedback_preserves_the_prior_receipt(self):
        model = Model(["type Maya\n", lambda: self.screen.push(2, jpeg("black")), 'press "enter"\nwait 100'],
                      ["press enter"], ["done Submitted"])
        self.assertEqual(await self.agent(model).run(), "Submitted")
        system, retry, _ = model.requests[1]
        self.assertNotIn("JSON", system)
        self.assertIn("type TEXT", system)
        self.assertIn("Remove quotes around key names", retry)
        self.assertIn("sent: type Maya", retry)
        self.assertEqual([c.args[0].line for c in self.screen.dispatch.await_args_list],
                         ["type Maya", "press enter"])

    async def test_streamed_type_preserves_literal_text_across_chunks_and_crlf(self):
        text = r'  "A\notes"  '
        model = Model(["ty", 'pe   "A\\', 'notes"  \r', "\npress enter\r\n"], ["done Submitted"])
        self.assertEqual(await self.agent(model).run(), "Submitted")
        typed, pressed = (call.args[0] for call in self.screen.dispatch.await_args_list)
        self.assertEqual((typed.verb, typed.args), ("type", (text,)))
        self.assertEqual((pressed.verb, pressed.args), ("press", ("enter",)))
        self.assertIn(f"sent: type {text}\n", model.requests[1][1])

    async def test_changing_goal_and_app_only_changes_the_supplied_data(self):
        # Hold observations and model replies fixed. Compare the actual planning,
        # action and review requests, including image selection.
        async def requests(goal, app):
            self.screen.keyboard_window = Frame.decode(1, jpeg(), window_id=27)
            self.screen.observe = AsyncMock(return_value=(self.screen.current, {"keyboard_target": app}))
            model = Model(["seen Ready\ndone Verified"])
            with (closing(Memory(":memory:", "test", goal)) as memory,
                  patch.object(Frame, "age_ms", 0),
                  patch.object(model, "stream", wraps=model.stream) as stream):
                await Agent(self.screen, model, memory, plan=True, log=lambda _: None).run()
            result = []
            for call in stream.call_args_list:
                system, prompt, *images = call.args
                prompt = call.kwargs.pop("prefix", "") + prompt
                self.assertIn(f"Goal: {goal}\n", prompt)
                prompt = prompt.replace(f"Goal: {goal}\n", "Goal: <goal>\n").replace(app, "<app>")
                result.append((system, prompt, images, call.kwargs))
            return result

        baseline = await requests("Check the shape color.", "DrawingPad")
        for goal, app in [("Compile hello world.", "Terminal"), ("Play Minecraft at mcjs.link.", "Safari"),
                          ("Sort the work queue by budget.", "Harbor Desk")]:
            with self.subTest(goal=goal):
                self.assertEqual(await requests(goal, app), baseline)

    async def test_seen_carries_facts_across_screens_without_counting_as_an_action(self):
        model = Model(["seen The badge nu", "mber is 72.\nclick 1 20 40\n", lambda: self.screen.push(2, jpeg("black"))],
                      ["seen A blank form.\ntype 72\npress enter\n", lambda: self.screen.push(3, jpeg())],
                      ["seen Saved.\ndone Entered the badge number"])
        self.assertEqual(await self.agent(model).run(), "Entered the badge number")
        self.assertIn("seen: The badge number is 72.", model.requests[1][1])
        self.assertEqual([c.args[0].line for c in self.screen.dispatch.await_args_list],
                         ["click 1 20 40", "type 72", "press enter"])
        self.assertIn("seen: Saved.", model.checks[-1][1])

    async def test_wait_reports_elapsed_time_without_repeating_identical_observations(self):
        model = Model(["click 1 40 20"], ["seen Pending\nwait 1"], ["seen Pending\ndone Done"])
        self.assertEqual(await self.agent(model).run(), "Done")
        self.assertIn("Last input sent", model.requests[-1][1])
        self.assertEqual(self.memory.history(10).count("seen: Pending"), 1)

    async def test_facts_beyond_a_common_prefix_survive_screen_changes(self):
        prefix = "The heading and opening text are unchanged. " * 5
        model = Model([f"seen {prefix}First fact.\nwait 1"],
                      [f"seen {prefix}Second fact.\nwait 1"], ["done Compared both views"])
        await self.agent(model).run()
        self.assertIn("First fact.", model.requests[-1][1])
        self.assertIn("Second fact.", model.requests[-1][1])

    async def test_identical_sent_actions_are_grouped_in_context_only(self):
        batch = "seen Pending\nnote Queued\nclick 1 40 20"
        model = Model([batch], [batch], ["done Arrived"])
        self.assertEqual(await self.agent(model).run(), "Arrived")
        prompt = model.requests[-1][1]
        self.assertEqual(prompt.count("note: Queued"), 1)
        self.assertEqual(prompt.count("seen: Pending"), 1)
        self.assertIn("sent ×2: click 1 40 20", prompt)
        self.assertEqual(self.memory.history(10).count("note: Queued"), 2)
        self.assertEqual(self.memory.history(10).count("sent: click 1 40 20"), 2)
        self.assertEqual(self.screen.dispatch.await_count, 2)

    async def test_plan_is_advisory_and_review_uses_real_evidence(self):
        self.memory.instruct("Select a report and check its title.")
        proposal = 'click 1 90 100'
        model = Model(["done Selected"], ["click 1 40 20"], ["done Report Q2"],
                      plan=proposal, reviews=["The title is missing.", "The title reads Report Q2.\nOK"])
        agent = Agent(self.screen, model, self.memory, plan=True, log=lambda _: None)
        self.assertEqual(await agent.run(), "Report Q2")
        self.screen.dispatch.assert_awaited_once()
        self.assertEqual(self.screen.dispatch.await_args.args[0].line, "click 1 40 20")
        self.assertIn(proposal, model.requests[0][1])
        self.assertNotIn(proposal, model.requests[1][1])
        self.assertIn("The title is missing.", model.requests[1][1])
        self.assertNotIn("The title is missing.", model.requests[2][1])
        self.assertNotIn("The title is missing.", model.checks[-1][1])
        self.assertNotIn("The title is missing.", self.memory.context())
        self.assertEqual([s for s, *_ in model.checks], [PLAN, REVIEW, REVIEW])
        self.assertIn(f"Goal: {self.memory.goal}", model.checks[0][1])
        self.assertIn("previous request: Review the list.", model.checks[0][1])
        self.assertEqual(model.checks[0][2], ())
        for _, prompt, images in model.checks[1:]:
            self.assertNotIn(proposal, prompt)
            self.assertEqual(len(images), 1)
        self.assertIn("sent: click 1 40 20", model.checks[-1][1])
        self.assertNotIn("reported: Selected", self.memory.history(10))
        self.assertIn("reported: Report Q2", self.memory.history(10))

    async def test_review_requires_evidence_and_an_explicit_final_approval(self):
        model = Model(["done First"], ["done Second"], ["done Third"],
                      reviews=["OK", "Title OK\nMissing confirmation.", "The confirmation is visible.\nOK"])
        self.assertEqual(await self.agent(model).run(), "Third")
        self.assertIn("Missing evidence for completion.", model.requests[1][1])
        self.assertIn("Missing confirmation.", model.requests[2][1])
        self.assertNotIn("Title OK", model.requests[2][1])
        self.assertEqual(self.memory.history(10).count("reported:"), 1)

    async def test_screen_change_mid_batch_keeps_remaining_actions(self):
        model = Model(["type Maya\n", lambda: self.screen.push(2, jpeg("black")),
                       "press enter\n"], ["done Rechecked"])
        self.assertEqual(await self.agent(model).run(), "Rechecked")
        self.assertEqual([call.args[0].line for call in self.screen.dispatch.await_args_list],
                         ["type Maya", "press enter"])
        self.assertNotIn("skipped:", model.requests[1][1])
        self.assertIn("sent: press enter", self.memory.history(5))

    async def test_unavailable_targets_and_failed_lookups_do_not_swallow_release(self):
        model = Model(["down w\nmove 1 999 999\ndelta 5 0\nread missing\nrecall 9\nup w"],
                      ["done Released"])
        self.assertEqual(await self.agent(model).run(), "Released")
        self.assertEqual([call.args[0].line for call in self.screen.dispatch.await_args_list],
                         ["down w", "up w"])
        for error in ("Point outside", "Set the cursor", "missing", "No saved view"):
            self.assertIn(error, model.requests[1][1])

    async def test_unconstrained_stream_respects_batch_limit_and_stop_boundary(self):
        model = Model(["note ok\n" * 6 + "click 1 10 20"], ["note checking\nstop premature"],
                      ["done finished"])
        self.assertEqual(await self.agent(model).run(), "finished")
        self.screen.dispatch.assert_not_awaited()
        history = self.memory.history(10)
        self.assertEqual(history.count("note: ok"), 6)
        self.assertIn("Command limit reached", history)
        self.assertIn("Use stop alone", history)
        self.assertNotIn("blocked:", history)

    async def test_editor_and_terminal_use_desktop_actions(self):
        self.memory.instruct("Write hello.py and run it in Terminal.")
        batches = [
            "open TextEdit", "press cmd+n", "press cmd+shift+t",
            "type print('Hello')\npress cmd+s", "type hello.py\npress enter",
            "open Terminal", "type python3 hello.py\npress enter",
        ]
        model = Model(*[[batch] for batch in batches], ["done Hello"])

        self.assertEqual(await self.agent(model, turns=8).run(), "Hello")
        self.assertEqual([args[0].line for args, _ in self.screen.dispatch.await_args_list],
                         [line for batch in batches for line in batch.splitlines()])

    async def test_default_turn_budget_and_override(self):
        model = Model([], ["done verified"])
        agent = Agent(self.screen, model, self.memory, first_turn=1000, log=lambda _: None)
        self.assertEqual(await agent.run(), "verified")
        self.assertEqual([m["turn"] for m in agent.metrics], [1000, 1001])
        for _, prompt, _ in model.requests + model.checks:
            self.assertNotIn("Turn ", prompt)
            self.assertNotIn("10000", prompt)
        with self.assertRaisesRegex(RuntimeError, r"Turn limit \(10000\)"):
            await Agent(self.screen, Model([]), self.memory, first_turn=10_000, log=lambda _: None).run()
        with self.assertRaisesRegex(RuntimeError, r"Turn limit \(1\)"):
            await self.agent(Model([]), turns=1).run()

    async def test_timer_does_not_block_streamed_input_or_zero_action_turns(self):
        with patch("agent.loop.monotonic_ns", return_value=0) as clock:
            def after_input():
                self.screen.dispatch.assert_awaited_once()
                model.used = 1  # Keep the live context across observations.
                clock.return_value = 250_000_000

            def expire():
                clock.return_value = 10_000_000_000

            model = Model(["timer 10000\npress a\n", after_input], [expire], [], ["done Checked"])
            agent = self.agent(model, turns=4)
            self.assertEqual(await asyncio.wait_for(agent.run(), 1), "Checked")
        self.assertEqual(self.screen.dispatch.await_args.args[0].line, "press a")
        self.assertEqual([m.get("timer_remaining_ms") for m in agent.metrics], [None, 9750, 0, None])
        self.assertEqual(agent.metrics[0]["timer_ms"], 10000)
        self.assertIn("Timer 9750 ms remaining.", model.requests[1][1])
        self.assertIn("timer: expired", model.requests[2][1])
        self.assertNotIn("timer:", model.requests[3][1])
        self.assertIn("timer: started 10000 ms\nsent: press a\ntimer: expired", model.checks[-1][1])

    async def test_timer_replacement_rearming_on_expiry_and_cancellation(self):
        with patch("agent.loop.monotonic_ns", return_value=0) as clock:
            def expire():
                clock.return_value = 1_000_000_000

            model = Model(["timer 5000\ntimer 1000\n", expire], ["timer 3000"], ["timer 0"], ["done OK"])
            agent = self.agent(model, turns=4)
            self.assertEqual(await asyncio.wait_for(agent.run(), 1), "OK")
        self.assertIn("timer: expired", model.requests[1][1])
        self.assertIn("Timer 3000 ms remaining.", model.requests[2][1])
        self.assertNotIn("Timer ", model.requests[3][1])
        self.assertIn("timer: cancelled", model.checks[-1][1])
        self.assertTrue(all(m["first_action_ms"] is None for m in agent.metrics))
        self.screen.dispatch.assert_not_awaited()

    async def test_zero_action_turns_observe_latest_without_waiting_for_a_redraw(self):
        def update():
            self.screen.push(2, jpeg("red"))
            self.screen.push(3, jpeg("black"))

        model = Model([], [], [], [update], ["done Checked"])
        agent = self.agent(model, turns=5)
        self.assertEqual(await asyncio.wait_for(agent.run(), 1), "Checked")
        self.assertEqual([m["frame"] for m in agent.metrics], [1, 1, 1, 1, 3])
        self.assertEqual(model.requests[-1][2], (jpeg("black"),))
        self.assertTrue(all(m["status"] == "ok" and not m["actions"] for m in agent.metrics))
        self.assertEqual(self.memory.history(10).strip(), "[1] reported: Checked")
        self.screen.dispatch.assert_not_awaited()

    async def test_zero_action_turns_count_toward_the_normal_limit(self):
        agent = self.agent(Model([], [], [], []), turns=4)
        with self.assertRaisesRegex(RuntimeError, r"Turn limit \(4\)"):
            await asyncio.wait_for(agent.run(), 1)
        self.assertEqual([m["turn"] for m in agent.metrics], [1, 2, 3, 4])
        self.assertEqual(self.memory.history(10), "")
        self.screen.dispatch.assert_not_awaited()

    async def test_preview_continues_through_eos_whitespace_and_seen_only(self):
        self.screen.dry_run = True
        model = Model([], [" \t\n"], ["seen Pending"], ["click 1 12 20"])
        agent = self.agent(model, turns=4)
        self.assertIn("Dry run", await asyncio.wait_for(agent.run(), 1))
        self.assertEqual([len(m["actions"]) for m in agent.metrics], [0, 0, 0, 1])
        self.assertIn("seen: Pending", self.memory.history(10))
        self.screen.dispatch.assert_awaited_once()

    async def test_failed_stream_does_not_flush_an_unterminated_action(self):
        # The unfinished line parses as a valid click, but the next chunk
        # might have continued the coordinate. Only the complete line can run.
        model = Model(["mo", "ve 1 5 6\ncli", "ck 1 100 1", ConnectionError("cut off")])
        agent = self.agent(model)
        with self.assertRaisesRegex(ConnectionError, "cut off"):
            await agent.run()
        failed, = agent.metrics
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"], "ConnectionError")
        self.assertIsNotNone(failed["first_action_ms"])
        self.assertNotIn("cut off", str(failed))
        self.screen.dispatch.assert_awaited_once()
        self.assertEqual(self.screen.dispatch.await_args.args[0].line, "move 1 5 6")
        self.assertIn("sent: move 1 5 6", self.memory.history(10))
        self.assertNotIn("click", self.memory.history(10))
        self.assertEqual(model.closed, 1)

    async def test_successful_stream_flushes_the_last_line_only_at_eof(self):
        self.screen.dry_run = True
        model = Model(["click 1 100 1", self.screen.dispatch.assert_not_awaited, "20"])
        await self.agent(model).run()
        self.screen.dispatch.assert_awaited_once()
        self.assertEqual(self.screen.dispatch.await_args.args[0].point, (100, 120))
        self.assertIn("dry-run: click 1 100 120", self.memory.history(1))

    async def test_small_change_at_target_keeps_click_and_next_key(self):
        def change():
            self.screen.push(2, jpeg(patch=(80, 80, 120, 120)))

        model = Model(["click 1 100 ", change, "100\npress enter\n"], ["done Rechecked"])
        agent = self.agent(model)
        self.assertEqual(await agent.run(), "Rechecked")
        self.assertEqual([call.args[0].line for call in self.screen.dispatch.await_args_list],
                         ["click 1 100 100", "press enter"])
        self.assertNotIn("skipped:", model.requests[1][1])
        self.assertEqual([m["frame"] for m in agent.metrics], [1, 2])

    async def test_done_must_be_alone(self):
        model = Model(["done First\n", "click 1 10 20\n"], ["note Progress\ndone Second"],
                      ["done Third"])
        self.assertEqual(await self.agent(model).run(), "Third")
        self.screen.dispatch.assert_not_awaited()
        self.assertEqual(self.memory.history(10).count("Use done alone"), 2)

    async def test_transport_error_after_multiple_commands_is_not_ignored(self):
        model = Model(["click 1 10 20\n", "click 1 30 40\n", ConnectionError("cut off")])
        with self.assertRaisesRegex(ConnectionError, "cut off"):
            await self.agent(model).run()
        self.assertEqual([call.args[0].line for call in self.screen.dispatch.await_args_list],
                         ["click 1 10 20", "click 1 30 40"])
        self.assertEqual(model.closed, 1)

    async def test_review_refreshes_covered_target_despite_unrelated_display_change(self):
        old = Frame.decode(1, jpeg(), window_id=33)
        new = Frame.decode(2, jpeg("black"), window_id=33)
        windows = iter([old, new])

        async def observe():
            self.screen.keyboard_window = next(windows)
            return self.screen.current, {"keyboard_target": "Editor"}

        self.screen.observe = observe
        model = Model(["done Saved\n", lambda: self.screen.push(2, jpeg("blue"))])
        self.assertEqual(await self.agent(model).run(), "Saved")
        _, prompt, images = model.checks[-1]
        self.assertEqual(images, (jpeg("blue"), new.source))
        self.assertIn("Image 2: keyboard window", prompt)
        self.assertIn('"keyboard_target":"Editor"', prompt)
        self.assertNotIn("Image 2 changed", prompt)

    async def test_replaced_window_is_not_evidence_for_completion(self):
        windows = iter([11, 12, 12, 12])

        async def observe():
            self.screen.keyboard_window = Frame.decode(1, jpeg(), window_id=next(windows))
            return self.screen.current, {"keyboard_target": "Editor"}

        self.screen.observe = observe
        model = Model(["done First"], ["done Second"])
        self.assertEqual(await self.agent(model).run(), "Second")
        self.assertIn("Keyboard window changed during final check", model.requests[1][1])
        self.assertEqual([call[0] for call in model.checks], [REVIEW])

    async def test_review_evidence_depends_on_window_change_regardless_of_action(self):
        first = Frame.decode(1, jpeg(), window_id=33)
        last = Frame.decode(2, jpeg("black"), window_id=33)
        other = Frame.decode(3, jpeg("black"), window_id=44)
        minor = Frame.decode(4, jpeg(patch=(40, 40, 45, 45)), window_id=33)

        async def observe():
            self.screen.keyboard_window = next(windows)
            return self.screen.current, {"keyboard_target": "Editor"}

        self.screen.observe = observe
        for action in ("move 2 20 20\nscroll 0 120", "press pagedown", "drag 1 10 10 to 1 10 90", "click 2 90 60", ""):
            with self.subTest(action=action):
                windows = iter([first, last, last])
                model = Model([action], ["done Read"])
                agent = self.agent(model)
                await agent.run()
                self.assertEqual(len(model.requests[1][2]), 2)
                for _, prompt, _ in model.requests + model.checks:
                    self.assertNotIn("changed in box", prompt)
                    self.assertNotIn("No visible change", prompt)
                _, prompt, images = model.checks[-1]
                self.assertEqual(images[1:], (last.source, first.source))
                self.assertIn("Image 3: earlier view of the same window. Image 2 is current.", prompt)
                self.assertEqual(agent.metrics[-1]["review"][0]["images"], 3)

        for target in (first, other, minor):
            windows = iter([first, target, target])
            model = Model(["move 2 20 20\nscroll 0 120"], ["done Read"])
            await self.agent(model).run()
            _, prompt, images = model.checks[-1]
            self.assertEqual(images[1:], (target.source,))
            self.assertNotIn("Image 3", prompt)

        # Minor edits leave the source view useful. Replace it on the next
        # substantial transition and clear it when changing windows.
        for third, expected in ((last, (last.source, first.source)),
                                (minor, (minor.source, last.source)), (other, (other.source,))):
            windows = iter([first, last, third, third])
            model = Model(["move 2 20 20\nscroll 0 120"], ["press down"], ["done Read"])
            await self.agent(model).run()
            self.assertEqual(model.checks[-1][2][1:], expected)
            self.assertTrue(all(len(request[2]) == 2 for request in model.requests))

        # A shared desktop can already have a window from a different instruction.
        windows = iter([first, first])
        model = Model(["done Read"])
        await self.agent(model).run()
        self.assertEqual(len(model.checks[-1][2]), 2)

    async def test_changed_screen_goes_to_reviewer_without_cancelling_done(self):
        model = Model(["done First\n", lambda: self.screen.push(2, jpeg("black"))])
        self.assertEqual(await self.agent(model).run(), "First")
        self.assertEqual(model.checks[-1][2], (jpeg("black"),))
        self.assertEqual(len(model.requests), 1)

    async def test_inspection_supplements_full_screen_for_one_turn(self):
        model = Model(["inspect 1 10 20 80 50\npress enter\n", lambda: self.screen.push(2, jpeg("black"))],
                      [], ["done verified"])
        self.assertEqual(await self.agent(model).run(), "verified")
        self.screen.dispatch.assert_awaited_once()
        self.assertEqual(self.screen.dispatch.await_args.args[0].line, "press enter")
        sizes = []
        for _, _, images in model.requests:
            sizes.append([])
            for image in images:
                with Image.open(BytesIO(image)) as view:
                    sizes[-1].append(view.size)
        self.assertEqual(sizes, [[(320, 200)], [(320, 200), (80, 50)], [(320, 200)]])
        self.assertIn("Image 2: detail of display, 80x50 pixels.", model.requests[1][1])

    async def test_recalled_frame_is_read_only_and_expires_before_review(self):
        model = Model([lambda: self.screen.push(2, jpeg("black"))],
                      ["recall 1"], ["click 2 10 20"], ["done Compared"])
        agent = self.agent(model, turns=4)
        self.assertEqual(await agent.run(), "Compared")
        self.assertFalse(agent.metrics[0]["planning"])
        self.assertIn("1 display", model.requests[1][1])
        self.assertEqual(model.requests[2][2], (jpeg("black"), jpeg()))
        self.assertIn("Image 2: past view from turn 1, read-only", model.requests[2][1])
        self.assertEqual(agent.metrics[2]["recalled_turn"], 1)
        self.assertEqual(model.requests[3][2], (jpeg("black"),))
        self.assertEqual(model.checks[-1][2], (jpeg("black"),))
        self.screen.dispatch.assert_not_awaited()

    async def test_recall_adds_only_one_historical_window_and_never_targets_it(self):
        windows = iter([11, 12, 12, 12, 12])

        async def observe():
            ident = next(windows)
            color = "black" if ident == 11 else "blue"
            self.screen.keyboard_window = Frame.decode(1, jpeg(color), window_id=ident)
            return self.screen.current, {"keyboard_target": "Editor"}

        self.screen.observe = observe
        model = Model([], ["recall 1"], ["click 3 2 2"], ["done Checked"])
        await self.agent(model, turns=4).run()
        self.assertEqual(model.requests[2][2], (jpeg(), jpeg("blue"), jpeg("black")))
        self.assertEqual(model.checks[-1][2], (jpeg(), jpeg("blue")))
        self.screen.dispatch.assert_not_awaited()

    async def test_crop_and_full_display_keep_independent_coordinates(self):
        for number, point in ((1, (5, 6)), (2, (15, 26))):
            with self.subTest(image=number):
                self.screen.dispatch.reset_mock()
                model = Model(["inspect 1 10 20 80 50"], [f"click {number} 5 6"], ["done Selected"])
                self.assertEqual(await self.agent(model).run(), "Selected")
                self.screen.dispatch.assert_awaited_once()
                command = self.screen.dispatch.await_args.args[0]
                self.assertEqual(command.point, point)
                self.assertIsNone(command.window_id)

    async def test_batches_can_span_focus_changes_and_use_the_same_frame(self):
        model = Model(["open Editor\npress cmd+n\ntype example\npress enter"],
                      ["move 1 12 14\ndown mouse1"], ["move 1 15 15\nup mouse1"], ["done verified"])
        agent = self.agent(model, turns=4)
        self.assertEqual(await agent.run(), "verified")
        self.assertEqual([args[0].line for args, _ in self.screen.dispatch.await_args_list],
                         ["open Editor", "press cmd+n", "type example", "press enter",
                          "move 1 12 14", "down mouse1", "move 1 15 15", "up mouse1"])
        self.assertIn("cursor 1 12 14", model.requests[2][1])
        self.assertEqual([m["frame"] for m in agent.metrics], [1, 1, 1, 1])

    async def test_use_newest_frame_while_stream_finishes_without_another_capture(self):
        model = Model(["click 1 10 20\n", lambda: self.screen.push(2, jpeg("gray")),
                       lambda: self.screen.push(3, jpeg("black"))], ["done ready"])
        agent = self.agent(model)
        self.assertEqual(await asyncio.wait_for(agent.run(), 1), "ready")
        self.assertEqual([m["frame"] for m in agent.metrics], [1, 3])
        system, prompt, images = model.requests[1]
        self.assertIn("Observations can lag", system)
        self.assertIn(f"Frame age at request ~{agent.metrics[1]['frame_age_ms']} ms", prompt)
        self.assertLess(agent.metrics[1]["frame_wait_ms"], 100)
        with Image.open(BytesIO(images[0])) as image:
            self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))

    async def test_continue_after_compaction_with_notes_file_and_summary(self):
        # Simulate a gateway reaching the watermark after one action batch.
        for i in range(61):
            self.memory.record("receipt", f"Checked row {i}")
        model = Model(
            ["note Only blue entries\nwrite rows blue\n", "append rows -42",
             lambda: setattr(model, "used", 85)],
            ["Rows 0 to 60 ", "checked."],
            ["read rows"],
            ["done Reviewed blue-42"],
        )
        agent = self.agent(model)
        self.assertEqual(await agent.run(), "Reviewed blue-42")
        self.assertEqual([system for system, _, _ in model.requests], [SYSTEM, SUMMARY, SYSTEM, SYSTEM])
        _, compact_prompt, image = model.requests[1]
        self.assertEqual(image, ())
        self.assertIn("Checked row 0", compact_prompt)
        resumed = model.requests[2][1]
        self.assertIn("virtual file: write rows", compact_prompt)
        for text in (self.memory.goal, "Rows 0 to 60 checked.", "Only blue entries", "Virtual files: rows",
                     "virtual file: append rows"):
            self.assertIn(text, resumed)
        self.assertNotIn("Checked row 0", resumed)
        self.assertIn("retrieved: blue-42", model.requests[3][1])
        self.assertEqual([m["window"] for m in agent.metrics], [0, 1, 1])
        self.assertEqual([len(m["summaries"]) for m in agent.metrics], [0, 1, 0])
        self.assertEqual(self.memory.window_index, 1)
        self.assertEqual(model.closed, 4)
        self.screen.dispatch.assert_not_awaited()
