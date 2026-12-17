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
        agent = self.agent(model)
        self.assertEqual(await agent.run(), "Reviewed")
        self.assertEqual(agent.metrics[0]["status"], "rejected")
        self.assertEqual(agent.metrics[0]["rejections"], [{"line": 1, "reason": "syntax"}])
        self.assertNotIn("Here is my plan", str(agent.metrics))
        self.screen.dispatch.assert_not_awaited()
        first, retry, detail = (req[1] for req in model.requests)
        self.assertIn("Output only commands", model.requests[0][0])
        self.assertNotIn("Output only commands", first)
        self.assertIn("Expected a command line", retry)
        self.assertNotIn("Here is my plan", retry)
        self.assertIn("Image 2: detail of display", detail)
        for system, prompt, _ in model.requests:
            self.assertNotIn("ask the user to uncover", " ".join(system.split()).lower())
            self.assertNotIn("stop", prompt)

    async def test_narration_is_invalid_and_empty_responses_still_observe(self):
        model = Model(["seen", ": private observation"], [], ["seen Pending\npress a"], ["done Checked"])
        agent = self.agent(model, turns=4)
        self.assertEqual(await agent.run(), "Checked")
        colon, empty, bare, _ = agent.metrics
        for turn in colon, bare:
            self.assertEqual(turn["status"], "rejected")
            self.assertEqual(turn["rejections"], [{"line": 1, "reason": "syntax"}])
        self.assertEqual(empty["status"], "ok")
        self.assertNotIn("rejections", empty)
        for system, prompt, _ in model.requests + model.checks:
            self.assertNotIn("seen", system + prompt)
        self.assertNotIn("private observation", str(agent.metrics))
        self.assertNotIn("private observation", self.memory.history(10))
        self.screen.dispatch.assert_not_awaited()

    async def test_rejections_track_line_numbers_without_losing_valid_inputs(self):
        model = Model(["click 1 500 500\npress a\npress secret-value"], ["done Checked"])
        agent = self.agent(model)
        self.assertEqual(await agent.run(), "Checked")
        turn = agent.metrics[0]
        self.assertEqual(turn["status"], "ok")
        self.assertEqual(turn["rejections"], [{"line": 1, "reason": "target"},
                                               {"line": 3, "reason": "syntax"}])
        self.assertNotIn("secret-value", str(turn))
        self.screen.dispatch.assert_awaited_once()
        self.assertEqual(self.screen.dispatch.await_args.args[0].line, "press a")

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
        self.assertIn("press enter", model.requests[1][1])

    async def test_quoted_key_feedback_preserves_the_prior_receipt(self):
        model = Model(["type Maya\n", lambda: self.screen.push(2, jpeg("black")), 'press "enter"\npress a'],
                      ["press enter"], ["done Submitted"])
        self.assertEqual(await self.agent(model).run(), "Submitted")
        system, retry, _ = model.requests[1]
        self.assertNotIn("JSON", system)
        self.assertIn("type TEXT", system)
        self.assertIn("Remove quotes around key names", retry)
        self.assertIn("type Maya", retry)
        self.assertEqual([c.args[0].line for c in self.screen.dispatch.await_args_list],
                         ["type Maya", "press enter"])

    async def test_streamed_type_preserves_literal_text_across_chunks_and_crlf(self):
        text = r'  "A\notes"  '
        model = Model(["ty", 'pe   "A\\', 'notes"  \r', "\npress enter\r\n"], ["done Submitted"])
        self.assertEqual(await self.agent(model).run(), "Submitted")
        typed, pressed = (call.args[0] for call in self.screen.dispatch.await_args_list)
        self.assertEqual((typed.verb, typed.args), ("type", (text,)))
        self.assertEqual((pressed.verb, pressed.args), ("press", ("enter",)))
        self.assertIn(f"type {text}\n", model.requests[1][1])

    async def test_changing_goal_only_changes_the_supplied_data(self):
        # Hold observations and model replies fixed. Compare the actual planning,
        # action and review requests, including image selection.
        self.screen.push(1, jpeg("blue"), display_id=27)

        async def requests(goal):
            model = Model(["done Verified"])
            with (closing(Memory(":memory:", "test", goal)) as memory,
                  patch.object(Frame, "age_ms", 0),
                  patch.object(model, "stream", wraps=model.stream) as stream):
                await Agent(self.screen, model, memory, plan=True, log=lambda _: None).run()
            result = []
            for call in stream.call_args_list:
                system, prompt, *images = call.args
                prompt = call.kwargs.pop("prefix", "") + prompt
                self.assertIn(f"Goal: {goal}\n", prompt)
                prompt = prompt.replace(f"Goal: {goal}\n", "Goal: <goal>\n")
                result.append((system, prompt, images, call.kwargs))
            return result

        baseline = await requests("Check the shape color.")
        for goal in ["Compile hello world.", "Play Minecraft at mcjs.link.", "Sort the work queue by budget."]:
            with self.subTest(goal=goal):
                self.assertEqual(await requests(goal), baseline)

    async def test_passive_turns_while_pending_do_not_add_input_or_history(self):
        frames = tuple(self.screen.frames.values())
        self.screen.observe = AsyncMock(side_effect=[
            (frames, {"pending": n}) for n in (0, 2, 1, 0, 0)
        ])
        model = Model(["click 1 40 20\npress a"], ["."], [], ["done Done"])
        agent = self.agent(model, turns=4)
        self.assertEqual(await agent.run(), "Done")
        for (system, prompt, _), pending in zip(model.requests, (0, 2, 1, 0), strict=True):
            self.assertEqual([s for s in prompt.splitlines() if s.startswith("pending ")],
                             [f"pending {pending}"] if pending else [])
            self.assertNotIn("Last input sent", prompt)
            self.assertIn("single period (.)", system)
            self.assertNotIn("wait", system + prompt)
            self.assertNotIn("seen", system + prompt)
            self.assertNotIn("cursor ", prompt)
        self.assertEqual([len(m["actions"]) for m in agent.metrics], [2, 0, 0, 0])
        self.assertEqual(self.screen.dispatch.await_count, 2)
        self.assertEqual(self.memory.history(10).splitlines(), [
            "[1] click 1 40 20", "[2] press a", "[3] reported: Done",
        ])

    async def test_active_inputs_clear_and_display_sizes_refresh_on_layout_change(self):
        first = self.screen.current
        self.screen.push(1, jpeg("blue"), display_id=42)
        both = tuple(self.screen.frames.values())
        self.screen.observe = AsyncMock(side_effect=[
            ((first,), {"held": ["shift", "mouse1"], "pending": 1}),
            (both, {"held": [], "pending": 0, "input_failed": [["type", "keyHeld"]]}),
            (both, {"held": [], "pending": 0}),
        ])
        model = Model([".", lambda: setattr(model, "used", 20)], ["."], ["stop Check"])
        await self.agent(model).run()
        first_prompt, changed, idle = (request[1] for request in model.requests)
        self.assertTrue(first_prompt.endswith("Displays 1=320x200\nheld shift mouse1\npending 1\nCommands only."))
        self.assertEqual(changed, "Displays 1=320x200 2=320x200\ninput_failed type keyHeld\nCommands only.")
        self.assertEqual(idle, "Commands only.")

    async def test_identical_sent_actions_are_grouped_in_context_only(self):
        batch = "note Queued\nclick 1 40 20"
        model = Model([batch], [batch], ["done Arrived"])
        self.assertEqual(await self.agent(model).run(), "Arrived")
        prompt = model.requests[-1][1]
        self.assertEqual(prompt.count("note Queued"), 1)
        self.assertIn("[2 lines ×2]\nnote Queued\nclick 1 40 20\n", prompt)
        self.assertEqual(self.memory.history(10).count("note Queued"), 2)
        self.assertEqual(self.memory.history(10).count("click 1 40 20"), 2)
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
        self.assertIn("click 1 40 20", model.checks[-1][1])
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
        self.assertIn("press enter", self.memory.history(5))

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
        agent = self.agent(model)
        self.assertEqual(await agent.run(), "finished")
        self.assertEqual(agent.metrics[0]["rejections"], [{"line": 7, "reason": "batch_limit"}])
        self.assertEqual(agent.metrics[1]["rejections"], [{"line": 2, "reason": "stop_mixed"}])
        self.screen.dispatch.assert_not_awaited()
        history = self.memory.history(10)
        self.assertEqual(history.count("note ok"), 6)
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

    async def test_inputs_stream_before_generation_finishes(self):
        commands = ["press a", "hold shift 100", "press b"]

        def check_dispatch():
            self.assertEqual([c.args[0].line for c in self.screen.dispatch.await_args_list], commands)

        model = Model(["press a\nho", "ld shift 100\npress b\n", check_dispatch], ["done Checked"])
        agent = self.agent(model)
        self.assertEqual(await asyncio.wait_for(agent.run(), 1), "Checked")
        self.assertIn("\n".join(commands), model.checks[-1][1])
        self.assertEqual(agent.metrics[0]["actions"][1]["verb"], "hold")

    async def test_wait_cannot_delay_or_dispatch_a_following_action(self):
        model = Model(["wait 5000\npress a"], ["done OK"])
        agent = self.agent(model)
        self.assertEqual(await asyncio.wait_for(agent.run(), 1), "OK")
        self.screen.dispatch.assert_not_awaited()
        self.assertEqual(agent.metrics[0]["status"], "rejected")
        self.assertIsNone(agent.metrics[0]["first_action_ms"])

    async def test_period_is_standalone_and_stops_streamed_dispatch(self):
        model = Model([".\n", "press a"], ["type .\n.\n", "press b"], ["done Checked"])
        agent = self.agent(model)
        self.assertEqual(await agent.run(), "Checked")
        self.assertEqual([m["status"] for m in agent.metrics], ["rejected", "ok", "ok"])
        for line, m in enumerate(agent.metrics[:2], 1):
            self.assertEqual(m["rejections"], [{"line": line, "reason": "observe_mixed"}])
        self.screen.dispatch.assert_awaited_once()
        self.assertEqual(self.screen.dispatch.await_args.args[0].line, "type .")

    async def test_period_drains_the_stream_and_propagates_transport_errors(self):
        agent = self.agent(Model([".\n", ConnectionError("cut off")]))
        with self.assertRaisesRegex(ConnectionError, "cut off"):
            await agent.run()
        self.assertEqual(agent.metrics[0]["status"], "failed")
        self.screen.dispatch.assert_not_awaited()

    async def test_zero_action_turns_observe_latest_without_waiting_for_a_redraw(self):
        def update():
            self.screen.push(2, jpeg("red"))
            self.screen.push(3, jpeg("black"))

        model = Model(["."], [" .\r", "\n"], [], [".", update], ["done Checked"])
        agent = self.agent(model, turns=5)
        self.assertEqual(await asyncio.wait_for(agent.run(), 1), "Checked")
        self.assertEqual([m["frame"] for m in agent.metrics], [1, 1, 1, 1, 3])
        self.assertEqual(model.requests[-1][2], (jpeg("black"),))
        self.assertTrue(all(m["status"] == "ok" and not m["actions"] for m in agent.metrics))
        self.assertEqual(self.memory.history(10).strip(), "[1] reported: Checked")
        self.screen.dispatch.assert_not_awaited()

    async def test_zero_action_turns_count_toward_the_normal_limit(self):
        agent = self.agent(Model(["."], [], ["."], []), turns=4)
        with self.assertRaisesRegex(RuntimeError, r"Turn limit \(4\)"):
            await asyncio.wait_for(agent.run(), 1)
        self.assertEqual([m["turn"] for m in agent.metrics], [1, 2, 3, 4])
        self.assertEqual(self.memory.history(10), "")
        self.screen.dispatch.assert_not_awaited()

    async def test_preview_continues_through_passive_turns(self):
        self.screen.dry_run = True
        model = Model(["."], [], [" \t\n"], ["click 1 12 20"])
        agent = self.agent(model, turns=4)
        self.assertIn("Dry run", await asyncio.wait_for(agent.run(), 1))
        self.assertEqual([len(m["actions"]) for m in agent.metrics], [0, 0, 0, 1])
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
        self.assertIn("move 1 5 6", self.memory.history(10))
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
        agent = self.agent(model)
        self.assertEqual(await agent.run(), "Third")
        self.assertEqual([m["status"] for m in agent.metrics], ["rejected", "ok", "ok"])
        self.assertEqual(agent.metrics[0]["rejections"], [{"line": 1, "reason": "done_mixed"}])
        self.screen.dispatch.assert_not_awaited()
        self.assertEqual(self.memory.history(10).count("Use done alone"), 2)

    async def test_transport_error_after_multiple_commands_is_not_ignored(self):
        model = Model(["click 1 10 20\n", "click 1 30 40\n", ConnectionError("cut off")])
        with self.assertRaisesRegex(ConnectionError, "cut off"):
            await self.agent(model).run()
        self.assertEqual([call.args[0].line for call in self.screen.dispatch.await_args_list],
                         ["click 1 10 20", "click 1 30 40"])
        self.assertEqual(model.closed, 1)

    async def test_each_action_uses_its_own_display_and_review_refreshes_all_of_them(self):
        self.screen.push(7, jpeg("blue"), display_id=42)
        self.screen.push(2, jpeg("green"), display_id=17)

        def update():
            self.screen.push(3, jpeg("red"), display_id=17)
            self.screen.push(2, jpeg("black"))

        model = Model(["click 3 10 20\nmove 1 30 40\nclick 2 50 60"], ["done Saved\n", update])
        agent = self.agent(model)
        self.assertEqual(await agent.run(), "Saved")
        self.assertEqual([(cmd.display_id, frame.display_id, frame.seq)
                          for (cmd, frame), _ in self.screen.dispatch.await_args_list],
                         [(17, 17, 2), (0, 0, 1), (42, 42, 7)])
        self.assertEqual([d["display_id"] for d in agent.metrics[0]["displays"]], [0, 42, 17])
        self.assertEqual([a["display_id"] for a in agent.metrics[0]["actions"]], [17, 0, 42])
        self.assertEqual(model.requests[0][2], (jpeg(), jpeg("blue"), jpeg("green")))
        _, prompt, images = model.checks[-1]
        self.assertEqual(images, (jpeg("black"), jpeg("blue"), jpeg("red")))
        self.assertIn("Displays 1=320x200 2=320x200 3=320x200", prompt)

    async def test_drag_between_displays_keeps_one_pressed_button(self):
        self.screen.push(7, jpeg("blue"), display_id=42)
        model = Model(["move 2 50 60\ndown mouse1\nmove 1 10 20\nup mouse1"], ["done Moved"])
        self.assertEqual(await self.agent(model).run(), "Moved")
        self.assertEqual([(cmd.verb, cmd.display_id, cmd.point)
                          for (cmd, _), _ in self.screen.dispatch.await_args_list],
                         [("move", 42, (50, 60)), ("down", 42, (50, 60)),
                          ("move", 0, (10, 20)), ("up", None, None)])
        self.assertNotIn("cursor ", model.requests[1][1])

    async def test_unplugged_display_is_never_replaced_with_a_different_one(self):
        self.screen.push(1, jpeg("blue"), display_id=35)

        def swap():
            del self.screen.frames[35]
            self.screen.push(1, jpeg("red"), display_id=43)

        model = Model(["click 2 ", swap, "10 20\nmove 1 5 6"], ["done Done"])
        self.assertEqual(await self.agent(model).run(), "Done")
        self.screen.dispatch.assert_awaited_once()
        self.assertEqual(self.screen.dispatch.await_args.args[0].line, "move 1 5 6")
        self.assertIn("skipped: command 1 (click)", model.requests[1][1])

    async def test_review_retries_if_display_configuration_changed(self):
        model = Model(["done First\n", lambda: self.screen.push(1, jpeg("blue"), display_id=47)],
                      ["done Second"])
        self.assertEqual(await self.agent(model).run(), "Second")
        self.assertIn("Display configuration changed during final check", model.requests[1][1])
        self.assertEqual([call[0] for call in model.checks], [REVIEW])

    async def test_review_keeps_the_last_significantly_changed_display_through_small_edits(self):
        self.screen.push(1, jpeg("black"), display_id=33)
        model = Model([lambda: self.screen.push(2, jpeg(), display_id=33)],
                      [lambda: self.screen.push(3, jpeg(patch=(40, 40, 45, 45)), display_id=33)],
                      ["done Read"])
        agent = self.agent(model)
        await agent.run()
        self.assertTrue(all(len(request[2]) == 2 for request in model.requests))
        _, prompt, images = model.checks[-1]
        self.assertEqual(images, (jpeg(), jpeg(patch=(40, 40, 45, 45)), jpeg("black")))
        self.assertIn("Image 3: earlier view of display 2. Image 2 is current.", prompt)
        self.assertEqual(agent.metrics[-1]["review"][0]["images"], 3)
        # A new instruction on the same desktop has independent visual history.
        model = Model(["done Read"])
        await self.agent(model).run()
        self.assertEqual(len(model.checks[-1][2]), 2)

    async def test_only_measured_positions_reach_the_model_while_relative_inputs_chain(self):
        self.screen.push(1, jpeg("blue"), display_id=21)
        frames = tuple(self.screen.frames.values())
        self.screen.observe = AsyncMock(side_effect=[
            (frames, {"pending": 0, "cursor": (21, 70, 60)}),
            (frames, {"pending": 1, "cursor": (0, 21, 30)}),
            (frames, {"pending": 0, "cursor": (0, 1, 2)}),
            (frames, {"pending": 0, "cursor": (0, 4, 5)}),
            (frames, {"pending": 0, "cursor": (21, 88, 90)}),
        ])
        model = Model(["delta 4 8"], ["delta 0 5"], ["scroll 0 40"], ["done Moved"])
        self.assertEqual(await self.agent(model, turns=4).run(), "Moved")
        self.assertEqual([(cmd.display_id, cmd.point) for (cmd, _), _ in self.screen.dispatch.await_args_list],
                         [(21, (74, 68)), (21, (74, 73)), (0, (1, 2))])
        expected = ["cursor 2 70 60", "cursor 1 21 30", "cursor 1 1 2", "cursor 1 4 5", "cursor 2 88 90"]
        for (_, prompt, _), position in zip(model.requests + model.checks, expected, strict=True):
            self.assertEqual([line for line in prompt.splitlines() if line.startswith("cursor ")], [position])

    async def test_pending_keyboard_input_does_not_pin_the_pointer(self):
        frames = tuple(self.screen.frames.values())
        self.screen.observe = AsyncMock(side_effect=[
            (frames, {"pending": 0, "cursor": (0, 10, 20)}),
            (frames, {"pending": 1, "cursor": (0, 70, 80)}),
            (frames, {"pending": 0, "cursor": (99, 20, 30)}),
            (frames, {"pending": 0}),
        ])
        model = Model(["press tab"], ["down mouse1\nup mouse1"], ["done Clicked"])
        self.assertEqual(await self.agent(model).run(), "Clicked")
        self.assertEqual(self.screen.dispatch.await_args_list[1].args[0].point, (70, 80))
        self.assertIn("cursor 1 70 80", model.requests[1][1])
        self.assertNotIn("cursor ", model.requests[2][1])
        self.assertNotIn("cursor ", model.checks[0][1])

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
        self.assertIn("Image 2: detail of display 1, 80x50 pixels.", model.requests[1][1])

    async def test_recalled_frame_is_read_only_and_expires_before_next_turn(self):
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
        self.assertEqual(model.checks[-1][2], (jpeg("black"), jpeg()))
        self.screen.dispatch.assert_not_awaited()

    async def test_secondary_detail_remains_actionable_alongside_read_only_recall(self):
        self.screen.push(1, jpeg("black"), display_id=49)
        model = Model([lambda: self.screen.push(2, jpeg("yellow"), display_id=49)],
                      ["inspect 2 10 20 80 50\nrecall 1"], ["click 4 2 2\nclick 3 5 6"], ["done Checked"])
        await self.agent(model, turns=4).run()
        _, prompt, images = model.requests[2]
        self.assertEqual(len(images), 4)
        self.assertEqual(images[:2], (jpeg(), jpeg("yellow")))
        self.assertEqual(images[3], jpeg("black"))
        self.assertIn("Image 3: detail of display 2", prompt)
        self.assertIn("Image 4: past view from turn 1, read-only", prompt)
        self.screen.dispatch.assert_awaited_once()
        command, frame = self.screen.dispatch.await_args.args
        self.assertEqual((command.display_id, frame.display_id, command.point), (49, 49, (15, 26)))

    async def test_crop_and_full_display_keep_independent_coordinates(self):
        for number, point in ((1, (5, 6)), (2, (15, 26))):
            with self.subTest(image=number):
                self.screen.dispatch.reset_mock()
                model = Model(["inspect 1 10 20 80 50"], [f"click {number} 5 6"], ["done Selected"])
                self.assertEqual(await self.agent(model).run(), "Selected")
                self.screen.dispatch.assert_awaited_once()
                command = self.screen.dispatch.await_args.args[0]
                self.assertEqual(command.point, point)
                self.assertEqual(command.display_id, 0)

    async def test_batches_can_span_focus_changes_and_use_the_same_frame(self):
        model = Model(["open Editor\npress cmd+n\ntype example\npress enter"],
                      ["move 1 12 14\ndown mouse1"], ["move 1 15 15\nup mouse1"], ["done verified"])
        agent = self.agent(model, turns=4)
        self.assertEqual(await agent.run(), "verified")
        self.assertEqual([args[0].line for args, _ in self.screen.dispatch.await_args_list],
                         ["open Editor", "press cmd+n", "type example", "press enter",
                          "move 1 12 14", "down mouse1", "move 1 15 15", "up mouse1"])
        self.assertNotIn("cursor ", model.requests[2][1])
        self.assertEqual([m["frame"] for m in agent.metrics], [1, 1, 1, 1])

    async def test_use_newest_frame_while_stream_finishes_without_another_capture(self):
        model = Model(["click 1 10 20\n", lambda: self.screen.push(2, jpeg("gray")),
                       lambda: self.screen.push(3, jpeg("black"))], ["done ready"])
        agent = self.agent(model)
        self.assertEqual(await asyncio.wait_for(agent.run(), 1), "ready")
        self.assertEqual([m["frame"] for m in agent.metrics], [1, 3])
        system, prompt, images = model.requests[1]
        self.assertIn("Observations can lag", system)
        self.assertNotIn("ms old", prompt)
        self.assertEqual(agent.metrics[1]["frame_age_ms"], agent.metrics[1]["displays"][0]["age_ms"])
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
