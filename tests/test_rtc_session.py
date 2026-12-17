"""Exercise the Mac fixture and a scripted agent over an ephemeral WebRTC service."""

import asyncio
from contextlib import redirect_stdout
from functools import partial
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
from PIL import Image

from agent.desktop import CLIENT, _launch
from rtc.client import header, native, options, session
from server.__main__ import app_for
from server.screen import RemoteScreen
from tests.rtc_probe import check_inputs
from tests.test_loop import Model

requires_client = unittest.skipUnless(CLIENT.is_file(), "Build the Mac fixture with make client")


class RTCSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        token = Path(self.enterContext(tempfile.TemporaryDirectory())) / "rtc.token"
        token.write_text("fixture-only\n")
        self.server = TestServer(app_for("fixture-only", lambda: self.model))
        self.addAsyncCleanup(self.server.close)
        await self.server.start_server()
        url = str(self.server.make_url("/rtc").with_scheme("ws"))
        self.args = options(["--fixture", "--url", url, "--token-file", str(token),
                             "--task", "Check the cards.", "--timeout", "10"])

    async def test_reject_missing_wrong_and_browser_credentials(self):
        async with ClientSession() as client:
            for headers in ({}, {"Authorization": "Bearer wrong"},
                            {"Authorization": "Bearer fixture-only", "Origin": "https://example.org"}):
                for path in ("/info", "/rtc"):
                    async with client.get(self.server.make_url(path), headers=headers) as response:
                        self.assertEqual(response.status, 401)

    async def run_fixture(self, *turns, panel=None, reader=None):
        self.model = Model(*turns)
        self.model.model = "scripted"
        self.metrics, self.out = StringIO(), StringIO()
        # Allow a busy CI machine time to decode the post-input heartbeat.
        with patch.object(RemoteScreen, "post_input_timeout", 2), redirect_stdout(self.out):
            async with asyncio.timeout(15):
                result = await session(self.args, panel=panel, reader=reader, metrics=self.metrics)
        self.assertEqual(result, 0, self.out.getvalue())
        return [json.loads(line) for line in self.metrics.getvalue().splitlines()]

    async def test_initial_prompt_precedes_signaling_and_capture(self):
        self.args.task = None
        with (patch("rtc.client.instruction", return_value="/quit") as ask,
              patch.object(ClientSession, "ws_connect") as connect, patch("rtc.client.native") as capture):
            await self.run_fixture(panel=object())
        self.assertIn("scripted", ask.await_args.args[2])
        connect.assert_not_called()
        capture.assert_not_called()

    @requires_client
    async def test_shutdown_drains_video_buffered_while_negotiating(self):
        # Make the first keyframes fill the reader before the sender starts.
        with patch("rtc.client._launch", partial(_launch, limit=1024)):
            async with asyncio.timeout(5), native(self.args) as proc:
                self.assertEqual((await header(proc))["event"], "layout")
                while not proc.stdout._paused:
                    await asyncio.sleep(.01)
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(proc.stdout.at_eof())

    @requires_client
    async def test_two_displays_input_receipt_and_post_input_video(self):
        before, after = await self.run_fixture(["cli", "ck 2 400 300\n."], ["done Red and blue"])
        _, prompt, images = self.model.requests[0]
        self.assertIn("Displays 1=1280x800 2=800x600", prompt)
        for jpeg, size, channel in zip(images, ((1280, 800), (800, 600)), (0, 2), strict=True):
            with Image.open(BytesIO(jpeg)) as image:
                self.assertEqual(image.size, size)
                rgb = image.getpixel((100, 100))
                self.assertGreater(rgb[channel], 220)
                self.assertLess(sum(rgb) - rgb[channel], 40)
        action, = before["actions"]
        receipt = action["native"]
        self.assertEqual((action["verb"], receipt["display"], receipt["source_display"]), ("click", 22, 22))
        self.assertEqual(receipt["seq"], before["displays"][1]["frame"])
        self.assertEqual(receipt["status"], "simulated")
        self.assertGreaterEqual(receipt["confirmed_to_input_ms"], 0)
        self.assertTrue(after["capture"]["aligned"])
        self.assertEqual(after["capture"]["through"]["22"], receipt["id"])
        self.assertGreaterEqual(after["capture"]["confirmed"]["22"], receipt["finished"])
        self.assertIn("Finished · Red and blue", self.out.getvalue())
        self.assertTrue(check_inputs([before, after]))

    @requires_client
    async def test_probe_detects_extra_click_despite_success_report(self):
        turns = await self.run_fixture(["click 1 640 400\nmove 2 400 300\nclick 2 400 300"], ["done Success"])
        with self.assertRaisesRegex(RuntimeError, "Expected one click"):
            check_inputs(turns)

    @requires_client
    async def test_pause_and_new_instruction_keep_the_session_but_replace_the_layout(self):
        with patch("rtc.client.instruction", side_effect=["/resume", "Check again.", "/quit"]) as ask:
            turns = await self.run_fixture(["stop Need help"], ["done Checked"], ["done Rechecked"],
                                           panel=object())
        self.assertEqual([call.args[2] for call in ask.await_args_list],
                         ["Need help", "Finished · Checked", "Finished · Rechecked"])
        self.assertEqual([call.kwargs["can_resume"] for call in ask.await_args_list], [True, False, False])
        self.assertEqual([m["capture"]["epoch"] for m in turns], [1, 2, 3])
        self.assertEqual(len({m["session"] for m in turns}), 1)
        self.assertIn("Goal: Check again.", self.model.requests[-1][1])

    @requires_client
    async def test_quitting_during_generation_cancels_the_agent(self):
        reader = asyncio.StreamReader()
        closed = asyncio.Event()

        async def stream(*args, **kwargs):
            try:
                yield "press "  # Partial commands must never reach the native queue.
                reader.feed_data(b"/quit\n")
                await asyncio.Future()
            finally:
                closed.set()

        with patch.object(Model, "stream", stream):
            await self.run_fixture(reader=reader)
        await asyncio.wait_for(closed.wait(), 2)
        self.assertNotIn("simulated", self.out.getvalue())
