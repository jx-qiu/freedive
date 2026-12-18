"""Foreground benchmark with desktop pixels outside the visible fixture masked."""
import asyncio

from PIL import Image

from agent.vision import Frame
from tests import live_workspace as suite
from tests.rtc_bench import stream_pixels


class MaskedSafari(suite.Safari):
    # Never attach an unmasked video track.
    decode = True
    stream = stream_pixels

    def visible_box(self, frame):
        return suite.pixel_box(self.displays[frame.display_id], self.fixture["content"])

    def masked(self, frame):
        pixels = Image.new("RGB", frame.size, "#707070")
        visible = self.visible_box(frame)
        if visible[2] > visible[0] and visible[3] > visible[1]:
            pixels.paste(frame.pixels.crop(visible), visible)
        for rect in self.fixture["covers"]:
            cover = suite.pixel_box(self.displays[frame.display_id], rect, outward=True)
            if cover[2] > cover[0] and cover[3] > cover[1]:
                pixels.paste("#707070", cover)
        return Frame.from_image(frame.seq, pixels, display_id=frame.display_id, captured=frame.captured)

    async def observe(self):
        frames, state = await super().observe()
        masked = await asyncio.to_thread(lambda: tuple(self.masked(frame) for frame in frames))
        fields = ("held", "pending", "input_failed", "video")
        return masked, {key: state[key] for key in fields if key in state}


async def main(args):
    if set(args.cases) - suite.CASES.keys():
        raise ValueError("Specify only browser fixtures")
    return await suite.main(args, MaskedSafari)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(suite.options())))
