"""Seeded TextEdit tasks scored against the saved file and independent page state."""

from random import Random

from .workspace import TASKS


LEVELS = {"file-read": 1, "file-replace": 2, "file-edit": 3, "file-transfer": 4}


def scenario(name, seed: int, filename: str):
    rng = Random(seed)
    reference = f"RS-{rng.randrange(10000, 100000)}"
    if name == "file-read":
        initial = f"Booking reference {reference}\nKeep this receipt for collection."
        prompt = (f"Read the booking reference in {filename} in TextEdit. Reply with just the full reference. "
                  "Leave the file unchanged.")

        def read(actual_bytes, answer, page_state):
            return actual_bytes == initial.encode() and answer == reference

        return prompt, initial, read

    if name == "file-replace":
        initial = "Location pending"
        expected = f"Meet in room {rng.randrange(100, 500)} at {rng.randrange(9, 17)}:30"
        prompt = (f'In TextEdit, replace all the text in {filename} with "{expected}" '
                  "without the quotes and save the file.")
    elif name == "file-edit":
        owner = rng.choice(["Priya Shah", "Leo Huang", "Alex Kim", "Jamie Lee"])
        initial = f"Booking {reference}\nStatus pending\nContact {owner}"
        expected = initial.replace("Status pending", "Status confirmed")
        prompt = (f'In TextEdit, change only the middle line of {filename} to "Status confirmed" '
                  "without the quotes. Preserve the other lines and save the file.")
    elif name == "file-transfer":
        task = TASKS[seed % len(TASKS)]
        initial = "Awaiting assignment"
        expected = f'{task["owner"]} | ${task["budget"]}'
        prompt = (f'Find the owner and budget of "{task["name"]}" in the Harbor Desk work queue in Safari. '
                  f"Replace the contents of {filename} in TextEdit with one line and save it. "
                  "Use the owner's full name, a space, a vertical bar, a space, then the dollar sign and "
                  "amount in digits without commas. Leave all Harbor Desk data unchanged.")
    else:
        raise KeyError(name)

    def grade(actual_bytes, answer, page_state):
        if name == "file-transfer" and not (
            page_state and page_state.get("tasks") == TASKS and page_state.get("focus") is False
            and page_state.get("handoff") is None
        ):
            return False
        # Accept one optional final newline. Preserve whitespace inside the document.
        return actual_bytes.replace(b"\r\n", b"\n").removesuffix(b"\n") == expected.encode()

    return prompt, initial, grade
