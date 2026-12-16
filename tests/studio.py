"""Seeded shape editor. Grade the actual arrangement and gestures from Safari."""

from functools import partial
import json
from pathlib import Path
from random import Random


PIECES = ("red circle", "red diamond", "green circle", "green square",
          "blue triangle", "blue square", "purple diamond", "purple triangle")


def layout(seed):
    """A four-column grid, an open drop site and a three-piece cycle to reproduce."""
    rng = Random(seed)
    anchor = rng.choice([i for i in range(12) if i % 4])
    grid = [None] * 12
    grid[anchor] = "green circle"
    places = [i for i in range(12) if i not in (anchor, anchor - 1)]
    for piece in PIECES:
        if piece != "green circle":
            grid[places.pop(rng.randrange(len(places)))] = piece

    reference = grid.copy()
    a, b, c = rng.sample([i for i, piece in enumerate(grid) if piece], 3)
    reference[a], reference[b], reference[c] = grid[b], grid[c], grid[a]
    return grid, reference


def grade(mode, state):
    if state.get("mode") != mode or type(state.get("seed")) is not int:
        return False
    grid, reference = layout(state["seed"])
    if mode == "compose":
        return state.get("grid") == reference and state.get("preview") is False
    if mode == "drag":
        grid[grid.index("blue triangle")] = None
        grid[grid.index("green circle") - 1] = "blue triangle"
        return state.get("grid") == grid
    if state.get("grid") != grid:
        return False
    if mode == "hold":
        return state.get("held") == "green square" and 1000 <= state.get("ms", 0) <= 1600
    if mode == "pick":
        return state.get("selection") == ["red diamond"]
    if mode == "pattern":
        wanted = [p for p in grid if p and (p.startswith("red ") or p.endswith(" diamond"))]
        return state.get("selection") == wanted
    return False


_TASKS = {
    "pick": (1, "In Studio, select the red diamond."),
    "drag": (2, "In Studio, drag the blue triangle into the empty cell immediately left of the green circle. "
             "Leave all other pieces in their original places."),
    "hold": (2, "In Studio, hold the left mouse button on the green square for 1.0 to 1.6 seconds, then release."),
    "pattern": (3, "In Studio, select all the red shapes and all the diamonds, each exactly once. "
                "Number the selection in reading order, left to right within each row, top row to bottom row."),
    "compose": (4, "In Studio, rearrange the pieces to match the reference layout exactly. "
                "Leave the editor showing the finished layout."),
}
CASES = {f"studio-{mode}": (prompt, partial(grade, mode)) for mode, (_, prompt) in _TASKS.items()}
LEVELS = {f"studio-{mode}": level for mode, (level, _) in _TASKS.items()}


def html(name, seed: int) -> str:
    grid, reference = layout(seed)
    config = dict(mode=name.removeprefix("studio-"), seed=seed, grid=grid, reference=reference)
    return Path(__file__).with_name("studio.html").read_text().replace("__CONFIG__", json.dumps(config))
