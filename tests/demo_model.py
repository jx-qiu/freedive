"""In-memory scripted inference for the offline AppKit directory demo."""

import asyncio
from collections import deque

from PIL import ImageChops

from agent.loop import PLAN
from agent.persistent import InferenceModel


class DemoModel(InferenceModel):
    backend = "script"

    def __init__(self):
        super().__init__("fixture-script")
        self.step = 0
        self.before = None

    async def open(self):
        return _Stream(self)

    def commands(self, request):
        prompt = request["prefix"] + request["prompt"]
        if request["system"] == PLAN:
            return ["Search the directory, then check the filtered results."]
        if not request["images"]:
            return ["Query saved. Check the heading after submitting."]

        if request["images"][0] is not None:
            self.frame = request["vision"][0].native.convert("L")
        frame = self.frame
        w, h = frame.size
        if self.step == 0:
            self.step = 1
            return [
                "note Check the result heading after using the Search button. The text field alone cannot confirm a successful search.",
                "write query Jev",
                f"inspect 1 0 0 {w} {h}",
            ]
        if self.step == 1:
            self.step = 2
            return [f"click 1 {round(298*w/720)} {round(150*h/440)}"]
        if self.step == 2:
            self.step = 3
            return ["read query"]

        # Compare only the heading and records, never the caret or button.
        results = frame.crop((0, round(h * 190 / 440), w, h)).resize((240, 84))
        if self.step == 3:
            if "retrieved: Jev" not in prompt:
                raise ValueError("Expected the query from task memory")
            self.before = results
            self.step = 4
            return ["type Jev", f"click 1 {round(623*w/720)} {round(150*h/440)}"]
        if ImageChops.difference(results, self.before).getextrema()[1] < 24:
            return []
        return ["done Results for Jev"]


class _Stream:
    """Use a small synthetic context to exercise a rollover mid-search."""

    def __init__(self, model):
        self.model = model
        self.events = deque([dict(type="ready", limit=100, slots=1)])
        self.used = 0

    async def send(self, message):
        commands = self.model.commands(message)
        for line in commands:
            cut = len(line) // 2
            for part in (line[:cut], line[cut:] + "\n"):
                self.events.append(dict(type="delta", text=part))
        self.used += 44
        self.events.append(dict(type="end", context_tokens=self.used, input_tokens=40,
                                output_tokens=5 if commands else 1, render_ms=0))

    async def receive(self):
        event = self.events.popleft()
        if event["type"] == "delta":
            await asyncio.sleep(.05)
        return event

    async def check(self):
        pass

    async def aclose(self):
        self.events.clear()
