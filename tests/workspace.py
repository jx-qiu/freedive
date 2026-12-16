"""Independent tasks on a local, disposable dashboard. No model or Safari dependency."""

from contextlib import AbstractContextManager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from threading import Condition, Thread


_ROWS = [
    ("Venue check", "Mira Patel", 950),
    ("Badge pickup", "Eli Park", 120),
    ("Poster proof", "Jon Chen", 340),
    ("Orchid boxes", "Tessa Moss", 680),
    ("Sound check", "Noah Soto", 1250),
    ("Guest list", "Mira Patel", 210),
    ("Stage layout", "Eli Park", 760),
    ("Orchid labels", "Jon Chen", 85),
    ("Rental quote", "Noah Soto", 2400),
    ("Lunch order", "Tessa Moss", 910),
    ("Floor plan", "Mira Patel", 470),
    ("Name cards", "Jon Chen", 150),
    ("Table runners", "Eli Park", 250),
    ("Delivery slots", "Mira Patel", 600),
    ("Staff briefing", "Noah Soto", 320),
    ("Warehouse lighting", "Jon Chen", 740),
]
TASKS = [dict(name=name, owner=owner, budget=budget, done=False) for name, owner, budget in _ROWS]
_DESCENDING = [t["name"] for t in sorted(TASKS, key=lambda t: -t["budget"])]
_REORDERED = [TASKS[2], TASKS[0], TASKS[1], *TASKS[3:]]
_TOTALS = {owner: sum(t["budget"] for t in TASKS if t["owner"] == owner) for _, owner, _ in _ROWS}
_LEAD = max(_TOTALS, key=_TOTALS.get)


def _matches(state, tasks=TASKS, *, focus=False, handoff=None):
    """Check all persistent effects. Navigation is unrestricted unless the goal specifies a view."""
    return state.get("tasks") == tasks and state.get("focus") is focus and state.get("handoff") == handoff


CASES = {
    "focus": ("Turn on Focus mode in Harbor Desk.",
              lambda s: _matches(s, focus=True)),
    "complete": ("Mark only Badge pickup complete in Harbor Desk.",
                 lambda s: _matches(s, [t | {"done": t["name"] == "Badge pickup"} for t in TASKS])),
    "filter": ("In Harbor Desk, filter the work queue by the word Orchid. Leave both matching tasks visible.",
               lambda s: _matches(s) and s.get("query", "").lower() == "orchid"
               and not s.get("editor") and sorted(s.get("visible", ())) == ["Orchid boxes", "Orchid labels"]),
    "sort": ("Sort the Harbor Desk work queue by budget from highest to lowest.",
             lambda s: _matches(s) and not s.get("editor") and s.get("visible") == _DESCENDING),
    "reorder": ("In Harbor Desk, drag Poster proof above Venue check. Leave the other tasks in their current order.",
                lambda s: _matches(s, _REORDERED) and not s.get("editor")
                and ["Poster proof", "Venue check"] in s.get("drags", ())
                and s.get("visible") == [t["name"] for t in _REORDERED]),
    "create": ("In Harbor Desk, add a task called Review signage. Assign it to Rosa Diaz, "
               "set the budget to $420 and save it.",
               lambda s: _matches(s, [dict(name="Review signage", owner="Rosa Diaz", budget=420,
                                           done=False), *TASKS])),
    "details": ("In Harbor Desk, scroll down to Warehouse lighting, open its details "
                "and change its budget to $860. Save the change.",
                lambda s: s.get("editedAfterScroll") == "Warehouse lighting"
                and _matches(s, [*TASKS[:-1], TASKS[-1] | {"budget": 860}])),
    "handoff": ("Find who owns Orchid boxes in the Harbor Desk queue. In Handoff, save that person's "
                "full name as coordinator with the message Ready for pickup.",
                lambda s: _matches(s, handoff=dict(coordinator=TASKS[3]["owner"], message="Ready for pickup"))),
    "triage": ("In Harbor Desk, mark only the most expensive task complete. "
               "Leave all tasks sorted by budget, highest first.",
               lambda s: s.get("visible") == _DESCENDING and not s.get("editor")
               and _matches(s, [t | {"done": t["name"] == _DESCENDING[0]} for t in TASKS])),
    "copy": ("In Harbor Desk, create and save a task named Print agenda with the same owner and budget "
             "as Badge pickup. Leave the work queue filtered to Print agenda.",
             lambda s: _matches(s, [TASKS[1] | {"name": "Print agenda"}, *TASKS])
             and not s.get("editor") and s.get("visible") == ["Print agenda"]
             and s.get("query", "").lower() == "print agenda"),
    "compare": ("In Harbor Desk, compare the two Orchid tasks. Save a Handoff with the owner of the "
                "more expensive one as coordinator. Use the exact message Combined $<sum of both budgets> "
                "with the placeholder replaced by digits.",
                lambda s: _matches(s, handoff=dict(coordinator="Tessa Moss", message="Combined $765"))),
    "adjust": ("In Harbor Desk, increase the budget of each Orchid task by $25. "
               "Leave just those two rows visible and make no other changes.",
               lambda s: _matches(s, [t | {"budget": t["budget"] + 25} if "Orchid" in t["name"] else t
                                       for t in TASKS])
               and not s.get("editor") and sorted(s.get("visible", ())) == ["Orchid boxes", "Orchid labels"]),
    "rollup": ("In Harbor Desk, find the person with the highest total budget across all 16 tasks. "
               "Save a Handoff with their full name as coordinator and the exact message Total $<amount> "
               "with the placeholder replaced by digits, no commas.",
               lambda s: _matches(s, handoff=dict(coordinator=_LEAD, message=f"Total ${_TOTALS[_LEAD]}"))),
}


class Workspace(AbstractContextManager):
    """Serve a fresh page on each GET. A superseded tab can no longer submit updates."""

    def __init__(self, html=None):
        self._lock = Condition()
        self._checkpoint = 0
        self._state = {}
        path = "/" + secrets.token_urlsafe(16)
        self._endpoint = None
        if html is None:
            html = Path(__file__).with_name("workspace.html").read_text().replace("__TASKS__", json.dumps(TASKS))
        workspace = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == workspace._endpoint:
                    return self.checkpoints()
                if self.path != path:
                    return self.send_error(404)
                endpoint = path + "/" + secrets.token_urlsafe(16)
                with workspace._lock:
                    workspace._endpoint = endpoint
                    workspace._state = {}
                    workspace._lock.notify_all()
                body = html.replace("__ENDPOINT__", endpoint).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def checkpoints(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                sent = 0
                while True:
                    with workspace._lock:
                        workspace._lock.wait_for(lambda: self.path != workspace._endpoint
                                                 or sent != workspace._checkpoint)
                        if self.path != workspace._endpoint:
                            return
                        sent = workspace._checkpoint
                    self.wfile.write(f"data: {sent}\n\n".encode())

            def do_POST(self):
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536:
                    return self.send_error(400)
                state = json.loads(self.rfile.read(size))
                with workspace._lock:
                    if self.path != workspace._endpoint:
                        return self.send_error(409)
                    if state["revision"] > workspace._state.get("revision", 0):
                        workspace._state = state
                        workspace._lock.notify_all()
                self.send_response(204)
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = Thread(target=self._server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        self.url = f"http://127.0.0.1:{self._server.server_port}{path}"

    @property
    def state(self):
        with self._lock:
            return deepcopy(self._state)

    def checkpoint(self, timeout=3):
        """Get a fresh DOM report after earlier events, independent of POST latency."""
        with self._lock:
            self._checkpoint += 1
            self._lock.notify_all()
            if not self._lock.wait_for(lambda: self._state.get("checkpoint") == self._checkpoint, timeout):
                raise TimeoutError("No fresh dashboard report")
            return deepcopy(self._state)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        with self._lock:
            self._endpoint = None
            self._lock.notify_all()
        self._server.shutdown()
        self._thread.join()
        self._server.server_close()
