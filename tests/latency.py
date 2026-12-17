"""Paired native latency benchmark. The only visible pixels sent are the guarded Safari fixture."""
import asyncio
from dataclasses import replace
from io import BytesIO
from time import monotonic
from unittest.mock import patch

from PIL import Image

from agent.vision import Frame
from tests import live_workspace as suite


class MaskedSafari(suite.Safari):
    mask = None
    guard_seconds = 0.

    async def observe(self, *, after_seq=-1):
        self.guard_seconds = 0.
        frame, state = await super().observe(after_seq=after_seq)
        self.observation_metrics["guard_ms"] = round(self.guard_seconds * 1000, 2)
        if not self.workspace:
            return frame, state  # Local setup only, before the agent starts.
        window = self.keyboard_window
        if not window or window.window_id != self.owned or state["keyboard_target"] != "Safari":
            raise suite.Boundary("window_changed")
        if self.mask is None or self.mask.pixels.size != frame.pixels.size:
            data = BytesIO()
            Image.new("RGB", frame.pixels.size, "#707070").save(data, format="JPEG")
            self.mask = Frame.decode(0, data.getvalue())
        display = replace(self.mask, seq=frame.seq, captured=frame.captured,
                          local_time=frame.local_time, encoding_ms=frame.encoding_ms)
        fields = ("keyboard_target", "target_visibility", "held", "pending", "input_failed")
        return display, {key: state[key] for key in fields if key in state}

    async def guard(self, *args):
        start = monotonic()
        try:
            return await _guard(*args)
        finally:
            self.guard_seconds += monotonic() - start


_guard = suite.fixture_guard


async def main(args):
    if set(args.cases) - suite.CASES.keys():
        raise ValueError("Specify only browser fixtures")
    model = suite.inference_client(args)
    async with MaskedSafari(execute=True) as screen:
        with patch.object(suite, "fixture_guard", screen.guard):
            return await suite.run_cases(screen, model, args)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(suite.options())))
