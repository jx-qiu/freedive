"""Local record of the model's incremental inputs and streamed text."""
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from gateway.skydive_gateway import image_label

from .loop import PLAN, REVIEW, SUMMARY


class RunTrace:
    def __init__(self, state, session, task):
        self.state = state
        self.session = session
        self.directory = Path("runs") / session
        self.task = task
        self.turn = None
        self.number = 0
        self.written = 0

    def flush_metrics(self, metrics):
        """Make completed and interrupted turns available during a pause."""
        if self.written == len(metrics):
            return
        with (self.state / "metrics.jsonl").open("a") as file:
            for event in metrics[self.written:]:
                print(json.dumps({"task": self.task, "session": self.session,
                                  "reasoning_effort": "none", **event}), file=file)
        self.written = len(metrics)

    def start(self, message, images, previous):
        self.number += 1
        kind = {PLAN: "plan", REVIEW: "review", SUMMARY: "summary"}.get(message["system"], "action")
        path = self.directory / f"{self.number:05}-{kind}.json"
        names = [f"{path.stem}-{i}.jpg" for i in range(1, len(images) + 1)]
        reused = [i for i, value in enumerate(message["images"], 1) if value is None]
        labels = [image_label(i, i in reused) for i in range(1, len(images) + 1)]
        record = dict(message, images=names, image_labels=labels, reused_slots=reused, previous=previous,
                      task=self.task, turn=self.turn, kind=kind, status="pending",
                      started=datetime.now(timezone.utc).isoformat())
        return RequestTrace(self.state, path, record, images)


class RequestTrace:
    def __init__(self, state, path, record, images):
        self.path = path
        self.file = state / path
        self.record = record
        self.output = []
        # Start disk I/O alongside inference. Only one update per window is in flight.
        self.started = asyncio.create_task(asyncio.to_thread(self._write_inputs, images))

    def _write_inputs(self, images):
        self.file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        for slot, (name, jpeg) in enumerate(zip(self.record["images"], images), 1):
            target = self.file.with_name(name)
            if slot in self.record["reused_slots"]:
                prior = Path(self.record["previous"]).stem
                try:
                    target.hardlink_to(self.file.with_name(f"{prior}-{slot}.jpg"))
                    continue
                except OSError:
                    pass  # Keep recording if an earlier screenshot was removed.
            target.write_bytes(jpeg)
        self._write_json()

    def _write_json(self):
        temp = self.file.with_suffix(".tmp")
        temp.write_text(json.dumps(self.record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.file)

    async def finish(self, status):
        try:
            await self.started
            self.record.update(status=status, output="".join(self.output))
            await asyncio.to_thread(self._write_json)
        except OSError as error:
            # A disk failure must not interfere with input dispatch or takeover.
            print(f"Could not save {self.path} ({error.strerror})", file=sys.stderr)
