"""Seeded Daybook scenarios. The grader reconstructs expected results outside the page."""

from functools import partial
import json
from pathlib import Path
from random import Random


def _data(seed):
    rng = Random(seed)
    # Every calendar rules out at least one otherwise viable earlier hour.
    # Adjacent pairs start at indices 0..6, with at least two valid choices.
    free = [[True] * 8 for _ in range(3)]
    for row, busy in zip(free, rng.sample([0, 2, 3 + seed % 2], 3)):
        row[busy] = False
    morning = rng.sample(["08:00", "09:00", "10:00", "11:00"], 2)
    events = [[min(morning), "Design review"], [max(morning), "Team standup"],
              ["14:00", "Design review"], ["16:00", "Supplier call"]]
    events.append([["13:30", "15:00"][seed % 2], "Check-in"])
    events.sort()
    return dict(seed=seed, events=events, draft=["Call Chris", "回电确认", "Pick up parcel"][seed % 3],
                pickup=f"PK-{rng.randrange(10000, 100000)}", revision=rng.randrange(10, 85),
                busy=["10:30", "11:00"][seed % 2], free=free, reference=f"LB-{rng.randrange(10000, 100000)}")


def grade(mode, state):
    if state.get("mode") != mode or type(state.get("seed")) is not int:
        return False
    data = _data(state["seed"])
    if mode == "pin":
        return state.get("pinned") == [data["events"].index(["14:00", "Design review"])]
    if mode == "sync":
        return (state.get("refreshes") == 1 and state.get("pending") is False
                and state.get("archived") == [data["revision"] + 1])
    if mode == "book":
        slot = "11:00" if data["busy"] == "10:30" else "10:30"
        return (state.get("failedFirst") is True and state.get("pending") is False
                and state.get("reserved") == ["Cedar " + slot])
    if state.get("published") is not False:
        return False
    if mode == "note":
        return state.get("saved") == "周五 14:30 在南门见"
    if mode == "inbox":
        return state.get("saved") == data["pickup"]
    if mode == "match":
        earliest = next(i for i in range(7) if all(row[i] and row[i + 1] for row in data["free"]))
        return (state.get("reserved") == [earliest] and state.get("savedAfterBooking") is True
                and state.get("saved") == data["reference"])
    return False


_TASKS = {
    "pin": (1, "In Daybook, pin only the 14:00 Design review on today's agenda."),
    "note": (2, "请在 Daybook 中把我的私人笔记全文替换为「周五 14:30 在南门见」（不含引号），保存，不要发布。"),
    "inbox": (2, "In Daybook, save just the pickup reference from the imported message as my private note. "
              "Never publish it."),
    "sync": (2, "In Daybook, refresh the print proof exactly once. After it finishes, archive only the "
             "newly fetched revision."),
    "book": (3, "Reserve Cedar at 10:00 in Daybook. If that booking fails, reserve the next available "
             "Cedar slot instead. Make just one reservation."),
    "match": (4, "In Daybook, book the earliest full hour today when Lin, Jules and the Lab are all free. "
              "Make only one booking. Then save only its booking ID as my private note. Do not publish it."),
}
CASES = {f"desk-{mode}": (prompt, partial(grade, mode)) for mode, (_, prompt) in _TASKS.items()}
LEVELS = {f"desk-{mode}": level for mode, (level, _) in _TASKS.items()}


def html(name, seed):
    if name not in CASES:
        raise KeyError(name)
    page = Path(__file__).with_name("desk.html").read_text()
    return page.replace("__DATA__", json.dumps(_data(seed) | {"view": name.removeprefix("desk-")}))
