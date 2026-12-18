"""Exercise the Mac fixture and a scripted agent over an ephemeral WebSocket service."""

import asyncio
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import ClientSession, WSMsgType, WSServerHandshakeError, web
from aiohttp.test_utils import TestServer

from agent.native import CLIENT, _launch
from agent.visual import VisualPipeline
from transport.client import header, native, options, session
from transport.link import PROTOCOL_VERSION, WS_PROTOCOL
from transport.media import pack
from tests.test_ws_media import encode, sample
from server.service import app_for, serve
from transport.doctor import check_inputs, main as doctor
from tests.test_loop import Model

requires_client = unittest.skipUnless(CLIENT.is_file(), "Build the Mac fixture with make client")


class WebSocketSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.modes = []
        self.model = Model()
        self.model.model = "scripted"

        def factory(mode):
            self.modes.append(mode)
            return self.model

        self.server = TestServer(app_for(factory))
        self.addAsyncCleanup(self.server.close)
        await self.server.start_server()
        url = str(self.server.make_url("/").with_scheme("ws"))
        self.args = options(["--fixture", "--url", url,
                             "--task", "Check the cards.", "--timeout", "10"])
        self.args.vision = None

    async def test_no_credentials_or_compression_and_no_browser_sessions(self):
        async with ClientSession() as client:
            async with client.ws_connect(self.args.url, protocols=(WS_PROTOCOL,), compress=15) as socket:
                self.assertEqual(socket.protocol, WS_PROTOCOL)
                self.assertEqual(socket.compress, 0)
                self.assertEqual(await socket.receive_json(), dict(model="scripted", trace=False, persistent=False))
            async with client.get(self.server.make_url("/"), headers={"Origin": "https://example.org"}) as response:
                self.assertEqual(response.status, 403)

    async def test_server_rejects_unversioned_and_unknown_clients_before_upgrade(self):
        async with ClientSession() as client:
            for offered in ((), ("unknown",), (f"freedive.v{PROTOCOL_VERSION + 1}",)):
                with self.subTest(offered=offered):
                    with self.assertRaises(WSServerHandshakeError) as caught:
                        await client.ws_connect(self.args.url, protocols=offered)
                    self.assertEqual(caught.exception.status, 409)
                    self.assertEqual(caught.exception.headers["X-Freedive-Protocol"], str(PROTOCOL_VERSION))

    async def test_doctor_recommends_pull_only_for_an_older_client(self):
        local = AsyncMock()
        local.wait.return_value = 0
        for version, hint in ((PROTOCOL_VERSION - 1, "make doctor"),
                              (PROTOCOL_VERSION + 1, "update the Freedive server"),
                              (PROTOCOL_VERSION, "Sec-WebSocket-Protocol")):
            offered = f"freedive.v{version}" if version != PROTOCOL_VERSION else "wrong"
            with (self.subTest(version=version), patch.dict(os.environ, FREEDIVE_URL=self.args.url),
                  patch("transport.doctor._launch", return_value=local),
                  patch.multiple("transport.client", PROTOCOL_VERSION=version, WS_PROTOCOL=offered),
                  patch("transport.client.native") as capture, redirect_stdout(StringIO())):
                with self.assertRaises(SystemExit) as caught:
                    await doctor()
                capture.assert_not_called()
                message = str(caught.exception)
                self.assertIn(hint, message)
                self.assertEqual("git pull" in message, version < PROTOCOL_VERSION)

    async def test_client_stops_before_capture_if_server_accepts_without_a_protocol(self):
        async def legacy(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json(dict(model="old", trace=False, persistent=False))
            return ws

        app = web.Application()
        app.router.add_get("/", legacy)
        async with TestServer(app) as server:
            self.args.url = str(server.make_url("/").with_scheme("ws"))
            with patch("transport.client.native") as capture, self.assertRaisesRegex(RuntimeError, "did not confirm"):
                await session(self.args)
            capture.assert_not_called()

    @requires_client
    async def test_doctor_checks_server_even_when_the_mac_needs_permissions(self):
        local = AsyncMock()
        local.wait.return_value = 1
        self.model = Model(["click 2 400 300"], ["done Red and blue"])
        self.model.model = "scripted"
        out = StringIO()
        with (patch.dict(os.environ, FREEDIVE_URL=self.args.url),
              patch("transport.doctor._launch", return_value=local) as launch,
              redirect_stdout(out), self.assertRaisesRegex(SystemExit, "Server check passed")):
            await doctor()
        launch.assert_awaited_once_with(CLIENT, "doctor")
        self.assertIn("Verified one simulated click", out.getvalue())
        self.assertNotIn("Ready.", out.getvalue())

    async def test_doctor_rejects_unreachable_server_after_local_success(self):
        local = AsyncMock()
        local.wait.return_value = 0
        with (patch("transport.doctor._launch", return_value=local),
              patch("transport.doctor.session", side_effect=ConnectionRefusedError("offline")),
              redirect_stdout(StringIO()), self.assertRaisesRegex(SystemExit, "FREEDIVE_URL")):
            await doctor()

    async def test_large_keyframe_and_new_layout_share_one_socket(self):
        self.model = Model(["done First"], ["done Second"])
        self.model.model = "scripted"
        # Legal filler NAL pushes the desktop IDR past aiohttp's default 4 MiB.
        picture, = encode([32])
        filler = b"\x00\x00\x01\x0c" + b"\xff" * (4 << 20) + b"\x80"
        async with (asyncio.timeout(8), ClientSession() as client,
                    client.ws_connect(self.args.url, protocols=(WS_PROTOCOL,)) as ws):
            await ws.receive_json()
            for epoch, ids in [(1, [11]), (2, [22, 11])]:
                displays = [dict(id=d, shotWidth=192, shotHeight=128) for d in ids]
                await ws.send_json(dict(op="start", epoch=epoch, task="check", goal="Read", displays=displays,
                                        execute=False, fixture=True, plan=False, budget=12000, turns=3))
                if epoch == 2:
                    await ws.send_bytes(pack(sample(11), b"obsolete"))
                    await ws.send_bytes(pack(sample(22, epoch=2, key=False), b"dependent"))
                for d in ids:
                    data = bytes(picture) + (filler if epoch == 1 else b"")
                    await ws.send_bytes(pack(sample(d, epoch=epoch), data))
                metrics = await ws.receive_json()
                self.assertEqual([d["display_id"] for d in metrics["metrics"]["displays"]], ids)
                self.assertEqual((await ws.receive_json())["status"], "finished")
                await ws.send_json(dict(op="paused", epoch=epoch, reason="Finished"))

    async def test_only_overlap_offers_decoded_frames_to_the_encoder(self):
        picture, = encode([32])
        for mode in ("demand", "overlap", "pixels"):
            self.model = Model(["done Checked"])
            vision = self.model.vision = VisualPipeline(mode, AsyncMock())
            async with (asyncio.timeout(5), ClientSession() as client,
                        client.ws_connect(self.args.url, protocols=(WS_PROTOCOL,)) as ws):
                await ws.receive_json()
                with self.subTest(mode=mode), patch.object(vision, "offer") as offer:
                    await ws.send_json(dict(op="start", epoch=1, task="check", goal="Read", vision=mode,
                                            displays=[dict(id=11, shotWidth=192, shotHeight=128)],
                                            execute=False, fixture=True, plan=False, budget=12000, turns=3))
                    await ws.send_bytes(pack(sample(), bytes(picture)))
                    self.assertEqual((await ws.receive_json())["op"], "metrics")
                    self.assertEqual((await ws.receive_json())["status"], "finished")
                    self.assertEqual(offer.call_count, int(mode == "overlap"))

    async def test_more_turns_without_receipts_and_metrics_without_more_turns(self):
        self.model = Model(["press a"], ["press b"], ["done Checked"])
        self.model.model = "scripted"
        async with (asyncio.timeout(5), ClientSession() as client,
                    client.ws_connect(self.args.url, protocols=(WS_PROTOCOL,)) as ws):
            await ws.receive_json()
            await ws.send_json(dict(op="start", epoch=1, task="check", goal="Type",
                                    displays=[dict(id=11, shotWidth=192, shotHeight=128)],
                                    execute=True, fixture=True, plan=False, budget=12000, turns=3))
            picture, = encode([32])
            await ws.send_bytes(pack(sample(), bytes(picture)))
            # The second command must arrive without another frame or receipt.
            first, second = await ws.receive_json(), await ws.receive_json()
            self.assertEqual([first["line"], second["line"]], ["press a", "press b"])
            for command in (first, second):
                # Receive turn 1 metrics while input 2 is still outstanding.
                await ws.send_json(dict(op="result", epoch=1, id=command["id"],
                                        received=2510061, started=2510061, finished=2510061.1))
                row = (await ws.receive_json())["metrics"]
                self.assertEqual(row["turn"], command["turn"])
                self.assertEqual(row["frame"], 1)
                self.assertEqual(row["capture"]["pending"], row["turn"] - 1)
                self.assertEqual(row["actions"][0]["native"]["status"], "simulated")
            self.assertEqual((await ws.receive_json())["metrics"]["turn"], 3)
            self.assertEqual((await ws.receive_json())["status"], "finished")

    async def run_fixture(self, *turns, panel=None, reader=None, exit_code=0):
        self.model = Model(*turns)
        self.model.model = "scripted"
        self.metrics, self.out = StringIO(), StringIO()
        with redirect_stdout(self.out):
            async with asyncio.timeout(15):
                result = await session(self.args, panel=panel, reader=reader, metrics=self.metrics)
        self.assertEqual(result, exit_code, self.out.getvalue())
        return [json.loads(line) for line in self.metrics.getvalue().splitlines()]

    async def test_initial_prompt_shows_settings_before_capture(self):
        self.args.task = None
        with (patch("transport.client.instruction", return_value="/quit") as ask,
              patch("transport.client.native") as capture):
            await self.run_fixture(panel=object())
        self.assertIn("scripted", ask.await_args.args[2])
        self.assertEqual(self.modes, ["demand"])
        capture.assert_not_called()

    @requires_client
    async def test_shutdown_drains_video_buffered_before_sending(self):
        # Make the first keyframes fill the reader before the sender starts.
        with patch("transport.client._launch", partial(_launch, limit=1024)):
            async with asyncio.timeout(5), native(self.args) as proc:
                self.assertEqual((await header(proc))["event"], "layout")
                while not proc.stdout._paused:
                    await asyncio.sleep(.01)
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(proc.stdout.at_eof())

    @requires_client
    async def test_client_can_specify_vision_mode(self):
        self.args.vision = "pixels"
        await self.run_fixture(["done Checked"])
        self.assertEqual(self.modes, ["demand", "pixels"])

    @requires_client
    async def test_two_displays_preserve_receipt_even_when_video_lags(self):
        before, after = await self.run_fixture(["cli", "ck 2 400 300\n."], ["done Red and blue"])
        self.assertEqual(self.modes, ["demand", "demand"])
        _, prompt, images = self.model.requests[0]
        self.assertIn("Displays 1=1280x800 2=800x600", prompt)
        for view, size, channel in zip(images, ((1280, 800), (800, 600)), (0, 2), strict=True):
            with view.image as image:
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
        self.assertIn("Finished · Red and blue", self.out.getvalue())
        capture = after["capture"]
        self.assertEqual(check_inputs([before, after]),
                         capture["through"]["22"] >= receipt["id"]
                         and capture["confirmed"]["22"] >= receipt["finished"])

    @requires_client
    async def test_timed_holds_allow_movement_and_early_release_across_turns(self):
        before, during, after = await self.run_fixture(
            ["hold w 5000\nhold 2 200 200 left 5000\ndelta 20 10"],
            ["up mouse1\nup w"], ["done Released"])
        self.assertEqual([a["verb"] for a in before["actions"]], ["hold", "hold", "delta"])
        self.assertTrue(all(a["native"]["status"] == "simulated"
                            for row in (before, during) for a in row["actions"]))
        actions = before["actions"] + during["actions"]
        self.assertEqual([a["native"]["id"] for a in actions], [1, 2, 3, 4, 5])
        self.assertEqual([a["verb"] for a in during["actions"]], ["up", "up"])
        self.assertEqual(after["actions"], [])
        for _, prompt, _ in self.model.requests:
            self.assertNotIn("pending", prompt)

    @requires_client
    async def test_doctor_detects_wrong_display_despite_success_report(self):
        turns = await self.run_fixture(["click 1 640 400"], ["done Red and blue"])
        with self.assertRaisesRegex(RuntimeError, "missed the center of display 2"):
            check_inputs(turns)

    @requires_client
    async def test_doctor_detects_extra_click_despite_success_report(self):
        turns = await self.run_fixture(["click 1 640 400\nmove 2 400 300\nclick 2 400 300"], ["done Success"])
        with self.assertRaisesRegex(RuntimeError, "Expected one click"):
            check_inputs(turns)

    @requires_client
    async def test_pause_and_new_instruction_keep_the_session_but_replace_the_layout(self):
        with patch("transport.client.instruction", side_effect=["/resume", "Check again.", "/quit"]) as ask:
            turns = await self.run_fixture(["stop Need help"], ["done Checked"], ["done Rechecked"],
                                           panel=object())
        self.assertEqual([call.args[2] for call in ask.await_args_list],
                         ["Need help", "Finished · Checked", "Finished · Rechecked"])
        self.assertEqual([call.kwargs["can_resume"] for call in ask.await_args_list], [True, False, False])
        self.assertEqual([m["status"] for m in turns], ["paused", "ok", "ok"])
        self.assertNotIn("Need help", self.metrics.getvalue())
        self.assertIn("blocked: Need help", self.model.requests[1][1])
        self.assertEqual([m["capture"]["epoch"] for m in turns], [1, 2, 3])
        self.assertEqual(len({m["session"] for m in turns}), 1)
        self.assertEqual(len(self.modes), 2)  # Metadata and one model across all instructions.
        self.assertIn("Goal: Check again.", self.model.requests[-1][1])

    @requires_client
    async def test_noninteractive_assistance_has_a_distinct_exit_status(self):
        turn, = await self.run_fixture(["stop Please unlock the document."], exit_code=2)
        self.assertEqual(turn["status"], "paused")
        self.assertIn("Please unlock the document.", self.out.getvalue())

    @requires_client
    async def test_steering_while_generating_discards_partial_input_and_keeps_history(self):
        reader = asyncio.StreamReader()
        closed = asyncio.Event()
        prompts = []

        async def stream(model, system, prompt, images, *, prefix, identities):
            prompts.append(prefix + prompt)
            if len(prompts) == 1:
                try:
                    yield "note read the label\npress "
                    reader.feed_data("改用第二个显示器。\n".encode())
                    await asyncio.Future()
                finally:
                    closed.set()
            else:
                reader.feed_eof()
                await asyncio.Future()

        with patch.object(Model, "stream", stream):
            turns = await self.run_fixture(reader=reader)
        self.assertTrue(closed.is_set())
        self.assertEqual(len(prompts), 2)
        self.assertIn("Goal: 改用第二个显示器。", prompts[1])
        self.assertIn("previous request: Check the cards.", prompts[1])
        self.assertIn("read the label", prompts[1])
        self.assertEqual(turns[0]["status"], "interrupted")
        self.assertFalse(any("native" in action for turn in turns for action in turn["actions"]))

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


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, FREEDIVE_PORT="0", clear=True))
        self.model = Model()
        self.model.model = "scripted"

    def factory(self, mode):
        self.mode = mode
        return self.model

    async def test_default_port_and_selected_interface(self):
        del os.environ["FREEDIVE_PORT"]
        os.environ["FREEDIVE_HOST"] = "192.0.2.10"
        with patch("server.service.web.TCPSite") as site:
            site.return_value.start = AsyncMock()
            async with serve(self.factory) as runner:
                site.assert_called_once_with(runner, "192.0.2.10", 80)
                site.return_value.start.assert_awaited_once()

    async def test_host_shutdown_closes_idle_peer_and_releases_port(self):
        state = self.root / "state"
        os.environ.update(FREEDIVE_STATE_DIR=str(state), FREEDIVE_TRACE="1", FREEDIVE_VISION="pixels")
        async with asyncio.timeout(5), ClientSession() as client:
            async with serve(self.factory) as runner:
                (host, port), = runner.addresses
                self.assertEqual(host, "127.0.0.1")
                self.assertEqual(self.mode, "pixels")
                self.assertTrue(state.is_dir())
                socket = await client.ws_connect(f"ws://{host}:{port}", protocols=(WS_PROTOCOL,))
                config = await socket.receive_json()
                self.assertEqual(config["model"], "scripted")
                self.assertTrue(config["trace"])
                self.assertTrue(config["persistent"])
            self.assertIn((await socket.receive()).type, (WSMsgType.CLOSED, WSMsgType.CLOSE))
            await socket.close()
            os.environ["FREEDIVE_PORT"] = str(port)
            async with serve(self.factory) as again:
                self.assertEqual(again.addresses, [(host, port)])

    async def test_bind_failure_does_not_disrupt_running_host(self):
        async with serve(self.factory) as runner:
            (host, port), = runner.addresses
            os.environ["FREEDIVE_PORT"] = str(port)
            with self.assertRaises(OSError):
                async with serve(self.factory):
                    self.fail("Second listener started on the same port")
            async with ClientSession() as client:
                async with client.ws_connect(f"ws://{host}:{port}", protocols=(WS_PROTOCOL,)) as result:
                    self.assertEqual(await result.receive_json(), dict(model="scripted", trace=False, persistent=False))

    @requires_client
    async def test_shutdown_cancels_active_generation(self):
        generating, closed = asyncio.Event(), asyncio.Event()

        async def stream(*args, **kwargs):
            try:
                generating.set()
                yield "press "
                await asyncio.Future()
            finally:
                closed.set()

        with patch.object(Model, "stream", stream), redirect_stdout(StringIO()) as output:
            async with asyncio.timeout(8):
                async with serve(self.factory) as runner:
                    (host, port), = runner.addresses
                    args = options(["--fixture", "--url", f"ws://{host}:{port}", "--task", "Test"])
                    client = asyncio.create_task(session(args, metrics=StringIO()))
                    await generating.wait()
                self.assertTrue(closed.is_set())
                with self.assertRaises(ConnectionError):
                    await client
            self.assertNotIn("simulated", output.getvalue())

    async def test_invalid_configuration_fails_before_listening(self):
        for key, value in (("FREEDIVE_PORT", "65536"), ("FREEDIVE_VISION", "unknown"),
                           ("FREEDIVE_TRACE", "1"), ("FREEDIVE_TRACE", "typo")):
            with self.subTest(key=key), patch.dict(os.environ, {key: value}), self.assertRaisesRegex(ValueError, key):
                async with serve(self.factory):
                    self.fail("Invalid settings allowed")
