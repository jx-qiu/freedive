"""One isolated WebRTC session per case. Guard and grade on the fixture host."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
import json
import secrets
from time import monotonic

import aiohttp
import av

from agent.actions import Command, parse
from rtc.client import authenticated, layout_for, negotiate, signaling
from rtc.media import VideoTrack, add_video


class Boundary(RuntimeError):
    """An attempted action exceeded the fixture's input boundary."""


def fixture_command(line, display, frame):
    """Decode only complete gestures supported by the local fixture guards."""
    verb = line.partition(" ")[0]
    if display is None:
        if verb not in {"open", "type", "press"}:
            raise Boundary("outside_workspace")
        try:
            return parse(line, [])
        except ValueError:
            raise Boundary("outside_workspace") from None
    if display != frame.display_id:
        raise Boundary("display_changed")
    parts = line.split()
    try:
        if verb in {"move", "click", "double"} and len(parts) == 3:
            args = tuple(map(int, parts[1:]))
        elif verb in {"drag", "scroll"} and len(parts) == 5:
            args = tuple(map(int, parts[1:]))
            if verb == "scroll" and max(map(abs, args[2:])) > 4096:
                raise Boundary("pointer_action")
        elif verb == "hold" and len(parts) == 6 and parts[1] == "mouse" and parts[4] == "left":
            args = int(parts[2]), int(parts[3]), "left", int(parts[5])
            if not 1 <= args[3] <= 5000:
                raise Boundary("pointer_action")
        else:
            raise Boundary("pointer_action")
    except ValueError:
        raise Boundary("pointer_action") from None
    command = Command(verb, args, line, display)
    width, height = frame.size
    for x, y in (command.point, command.destination or command.point):
        if not (0 <= x < width and 0 <= y < height):
            raise Boundary("outside_content")
    return command


def encoder(size):
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height = size
    codec.pix_fmt = "yuv420p"
    codec.time_base = Fraction(1, 30)
    codec.gop_size = 15
    codec.options = {"tune": "zerolatency", "preset": "ultrafast", "profile": "baseline", "crf": "14"}
    return codec


def encode(codec, pixels, seq):
    frame = av.VideoFrame.from_image(pixels)
    frame.pts = seq
    packet, = codec.encode(frame)
    return packet.is_keyframe, bytes(packet)


async def stream_pixels(screen, tracks, progress):
    """Encode only synthetic or already masked pixels. Keep a contiguous video sequence."""
    codecs = {d: encoder((info["shotWidth"], info["shotHeight"])) for d, info in screen.displays.items()}
    sequences = dict.fromkeys(tracks, 0)
    last_native = {}
    while True:
        start = monotonic()
        through, cursor = progress.through, progress.cursor
        frames, state = await screen.observe()
        for frame in frames:
            display = frame.display_id
            if "video" in state:
                # A masked frame retains its native confirmation time even if
                # local decoding or the fixture guard took a long time.
                meta = state["video"][display]
                if meta["seq"] == last_native.get(display):
                    continue
                last_native[display] = meta["seq"]
                through = progress.through if meta["confirmed"] >= progress.finished else 0
            else:
                meta = dict(captured=start, held=[], pending=0, cursor=cursor)
            sequences[display] += 1
            seq = sequences[display]
            key, data = await asyncio.to_thread(encode, codecs[display], frame.pixels, seq)
            tracks[display].push(dict(meta, display=display, epoch=1, seq=seq, key=key, through=through), data)
        await asyncio.sleep(max(0, .08 - (monotonic() - start)))


@dataclass
class Progress:
    through: int = 0
    finished: float = 0
    turns: int = 0
    cursor: list[int] | None = None


async def controls(link, screen, progress, name, trace):
    while True:
        event = await link.read()
        if event["op"] == "metrics":
            row = event["metrics"]
            progress.turns = max(progress.turns, row["turn"])
            if trace:
                print(json.dumps({"case": name, "metrics": row}), flush=True)
        elif event["op"] == "input":
            progress.turns = event["turn"]
            start = monotonic()
            frame = screen.frames.get(event["sourceDisplay"])
            if not frame or event["epoch"] != 1 or event["id"] != progress.through + 1:
                raise Boundary("window_changed")
            if trace:
                print("  →", event["line"], flush=True)
            cmd = fixture_command(event["line"], event["display"], frame)
            error = await screen.act(cmd, frame)
            if cmd.point and not error:
                progress.cursor = [cmd.display_id, *(cmd.destination or cmd.point)]
            progress.through = event["id"]
            progress.finished = monotonic()
            link.send(dict(op="result", epoch=1, id=progress.through, received=start, started=start,
                           finished=progress.finished, error=error))
        elif event["op"] == "pause":
            message = event["message"]
            if trace:
                print(message, flush=True)
            progress.turns = event["turn"]
            status = event["status"]
            return status, message.removeprefix("Finished · ") if status == "finished" else ""
        elif event["op"] == "cancel":
            await screen.cancel_inputs()


@asynccontextmanager
async def benchmark_runner(args):
    """Authenticate before opening applications. Each case gets a fresh peer and task."""
    async with authenticated(args) as service:
        _, config = service
        print(f"WebRTC · {args.url} · {config['model']}", flush=True)
        if config["trace"]:
            print("Server saves model images and conversations.", flush=True)
        elif config["persistent"]:
            print("Server stores text history.", flush=True)
        yield partial(run_skydive, service)


async def run_skydive(service, screen, name, prompt, args):
    progress = Progress()
    answer = ""
    try:
        async with signaling(args.url, *service) as (ws, link):
            tracks = {display: VideoTrack() for display in screen.displays}
            for track in tracks.values():
                add_video(link.pc, track)
            await negotiate(link, ws)
            link.send(dict(op="start", epoch=1, task=secrets.token_hex(8), goal=prompt,
                           displays=layout_for(screen.displays.values(), tracks),
                           execute=True, fixture=screen.simulated, plan=False, budget=12000,
                           timeout=args.timeout, turns=args.turns, vision=args.vision))
            try:
                async with asyncio.timeout(args.timeout):
                    status, answer = await link.run(ws, screen.stream(tracks, progress),
                                                    controls(link, screen, progress, name, args.trace))
            except TimeoutError:
                status = "timeout"
    except Boundary as error:
        status = "boundary_" + str(error)
    except aiohttp.ClientError as error:
        raise RuntimeError("Could not connect to the WebRTC agent") from error
    return status, progress.turns, bool(answer), answer
