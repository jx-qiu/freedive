"""Foreground benchmark with desktop pixels outside the visible fixture masked."""
import asyncio
from io import BytesIO
from time import monotonic

from PIL import Image

from agent.vision import Frame
from tests import live_workspace as suite


class MaskedSafari(suite.Safari):
    # Apply the mask in capture coordinates before resizing or inspecting.
    original = True

    def visible_box(self, frame):
        return suite.pixel_box(self.displays[frame.display_id], self.fixture["content"])

    def masked(self, frame):
        pixels = Image.new("RGB", frame.size, "#707070")
        visible = self.visible_box(frame)
        if visible[2] > visible[0] and visible[3] > visible[1]:
            with Image.open(BytesIO(frame.source)) as source:
                pixels.paste(source.crop(visible), visible)
        for rect in self.fixture["covers"]:
            cover = suite.pixel_box(self.displays[frame.display_id], rect, outward=True)
            if cover[2] > cover[0] and cover[3] > cover[1]:
                pixels.paste("#707070", cover)
        data = BytesIO()
        pixels.save(data, format="JPEG", quality=90)
        return Frame.decode(frame.seq, data.getvalue(), display_id=frame.display_id,
                            captured=frame.captured, received=frame.local_time + frame.encoding_ms / 1000,
                            encoding_s=frame.encoding_ms / 1000)

    async def check(self):
        start = monotonic()
        fixture = await super().check()
        self.observation_metrics["guard_ms"] = round((monotonic() - start) * 1000, 2)
        return fixture

    async def observe(self, inspection=None):
        frames, state = await super().observe()
        masked = await asyncio.to_thread(lambda: tuple(self.masked(frame) for frame in frames))
        fields = ("held", "pending", "input_failed")
        return masked, {key: state[key] for key in fields if key in state}


async def main(args):
    if set(args.cases) - suite.CASES.keys():
        raise ValueError("Specify only browser fixtures")
    model = suite.inference_client(args)
    async with MaskedSafari(execute=True) as screen:
        return await suite.run_cases(screen, model, args)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(suite.options())))
