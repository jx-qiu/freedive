"""Task-scoped text memory. Raw events and virtual files stay in SQLite.

The prompt budget estimates three UTF-8 bytes per token. It applies to the
memory block only, excluding model instructions, current images and output.
"""

from collections.abc import Awaitable, Callable, Iterator
from itertools import groupby
from pathlib import Path
import sqlite3


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _clip(text: str, limit: int) -> str:
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    return data[:limit - 3].decode("utf-8", "ignore") + "…"


class Memory:
    """One active user instruction per session, with previous requests in history."""

    def __init__(self, path: str | Path, task_id: str, goal: str, budget: int = 12000, recent: int = 16):
        if not task_id.strip() or not task_id.isprintable() or len(task_id) > 256:
            raise ValueError("invalid task id")
        if budget < 128 or recent < 0:
            raise ValueError("budget must be at least 128 tokens and recent must be nonnegative")
        self.task_id = task_id
        self._limit = budget * 3
        self._recent = recent
        self._db = sqlite3.connect(path)
        try:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    task TEXT PRIMARY KEY, goal TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',
                    through INTEGER NOT NULL DEFAULT 0, window_index INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, task TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS task_events ON events(task, id);
                CREATE INDEX IF NOT EXISTS task_notes ON events(task, kind, id);
                CREATE TABLE IF NOT EXISTS files (
                    task TEXT NOT NULL, name TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY(task, name)
                );
            """)
            self.instruct(goal)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._db.close()

    def instruct(self, text: str) -> None:
        """Archive the prior request and pin the new instruction atomically."""
        if not text.strip():
            raise ValueError("empty goal")
        if _size(text) > self._limit // 5:
            raise ValueError(
                f"goal exceeds {self._limit // 5} UTF-8 bytes. Shorten it or increase the memory budget"
            )
        with self._db:
            self._db.execute("""
                INSERT INTO events(task, kind, body)
                SELECT task, 'previous request', goal FROM tasks WHERE task=? AND goal<>?
            """, (self.task_id, text))
            self._db.execute("""
                INSERT INTO tasks(task, goal) VALUES (?, ?)
                ON CONFLICT(task) DO UPDATE SET goal=excluded.goal
            """, (self.task_id, text))

    def _state(self) -> tuple[int, int, str, str]:
        return self._db.execute(
            "SELECT window_index, through, summary, goal FROM tasks WHERE task=?", (self.task_id,)
        ).fetchone()

    @property
    def goal(self) -> str:
        return self._state()[3]

    @property
    def window_index(self) -> int:
        return self._state()[0]

    def record(self, kind: str, text: str) -> None:
        if not kind.strip() or not kind.isprintable() or len(kind) > 64:
            raise ValueError("invalid event kind")
        with self._db:
            self._db.execute("INSERT INTO events(task, kind, body) VALUES (?, ?, ?)", (self.task_id, kind, text))

    def note(self, text: str) -> None:
        self.record("note", text)

    @staticmethod
    def _check_name(name: str) -> None:
        if (not name.isprintable() or "\\" in name or _size(name) > 256
                or any(p.strip() in ("", ".", "..") for p in name.split("/"))):
            raise ValueError("expected a relative virtual file name")

    def write(self, name: str, text: str, append: bool = False) -> None:
        self._check_name(name)
        with self._db:
            self._db.execute("""
                INSERT INTO files(task, name, body) VALUES (?, ?, ?)
                ON CONFLICT(task, name) DO UPDATE SET
                    body = CASE WHEN ? THEN files.body || excluded.body ELSE excluded.body END
            """, (self.task_id, name, text, append))

    def read(self, name: str) -> str:
        self._check_name(name)
        row = self._db.execute("SELECT body FROM files WHERE task=? AND name=?", (self.task_id, name)).fetchone()
        if row is None:
            raise FileNotFoundError(name)
        return row[0]

    def _events(self, after: int, through: int, *, newest_first: bool) -> Iterator[tuple[int, str]]:
        # Limit the amount SQLite materializes even for very long tool results.
        order = "DESC" if newest_first else "ASC"
        cap = self._limit // 4 - 1
        rows = self._db.execute(
            f"SELECT id, kind, substr(body, 1, ?) FROM events WHERE task=? AND id>? AND id<=? ORDER BY id {order}",
            (cap, self.task_id, after, through),
        )
        for event_id, kind, text in rows:
            yield event_id, _clip(f"[{event_id}] {kind}: {text}", cap) + "\n"

    @staticmethod
    def _group_actions(lines):
        """Display repeated notes and receipts once. Keep the original events for history."""
        def distinct_notes():
            last_note = None
            for line in lines:
                body = line.partition("] ")[2]
                if body.startswith("note: "):
                    if body == last_note:
                        continue
                    last_note = body
                yield line

        for body, group in groupby(distinct_notes(), lambda line: line.partition("] ")[2]):
            if not body.startswith("acked: "):
                yield from group
                continue
            first = next(group)
            repeats = sum(1 for _ in group)
            yield first if not repeats else first.replace("acked:", f"acked ×{repeats + 1}:", 1)

    def _tail(self, after: int, limit: int, count: int | None = None, through: int = 2**63 - 1) -> str:
        lines = []
        for _, line in self._events(after, through, newest_first=True):
            limit -= _size(line)
            if limit < 0 or (count is not None and len(lines) >= count):
                break
            lines.append(line)
        lines.reverse()
        return "".join(self._group_actions(lines) if count is None else lines)

    def history(self, n: int, before: int = 2**63) -> str:
        """One page of events in chronological order, including prior windows."""
        return self._tail(0, self._limit, n, before - 1)

    def _header(self, window: int, through: int, summary: str, goal: str) -> str:
        limit = self._limit
        header = f"Goal: {goal}\nMemory segment: {window}\n"
        if summary:
            header += f"Summary: {_clip(summary, limit // 8)}\n"
        # Notes already in the active window are shown with the other events.
        notes = self._db.execute(
            "SELECT substr(body, 1, ?) FROM events WHERE task=? AND kind='note' AND id<=? ORDER BY id DESC LIMIT 6",
            (limit // 12, self.task_id, through),
        )
        pinned = _clip(" | ".join(r[0] for r in notes), limit // 12)
        if pinned:
            header += f"Notes: {pinned}\n"
        names = self._db.execute("SELECT name FROM files WHERE task=? ORDER BY name LIMIT 32", (self.task_id,))
        files = _clip(", ".join(r[0] for r in names), limit // 16)
        if files:
            header += f"Virtual files: {files}\n"
        return header + "Recent events:\n"

    def context(self) -> str:
        window, through, summary, goal = self._state()
        header = self._header(window, through, summary, goal)
        return header + self._tail(through, self._limit - _size(header))

    def cursor(self) -> int:
        return self._db.execute("SELECT coalesce(max(id),0) FROM events WHERE task=?", (self.task_id,)).fetchone()[0]

    def since(self, cursor: int) -> str:
        """Receipts and feedback since the previous observation was submitted."""
        return self._tail(cursor, self._limit)

    async def _summarize(self, summarize, header, summary, lines):
        try:
            response = await summarize(_clip(header + lines, self._limit))
            result = _clip(response.strip(), self._limit // 8)
        except (RuntimeError, OSError):
            result = ""
        if result:
            return result
        # Keep both previous state and recent evidence if the provider failed.
        tail = lines.encode("utf-8")[-(self._limit // 16):].decode("utf-8", "ignore")
        return "… " + _clip(summary, self._limit // 24) + " " + tail

    async def prepare_rollover(self, summarize):
        """Freeze a prefix before the first await. Publish only between actions."""
        window, through, summary, goal = self._state()
        batch = list(self._events(through, self.cursor(), newest_first=False))
        keep = self._limit // 4
        for _ in range(min(self._recent, len(batch) - 1)):
            keep -= _size(batch[-1][1])
            if keep < 0:
                break
            batch.pop()
        header = self._header(window, through, "", goal)
        lines = ""
        for through, line in batch:
            if lines and _size(header + summary + lines + line) > self._limit - 16:
                summary = await self._summarize(summarize, header + summary + "\n", summary, lines)
                lines = ""
            lines += line
        if lines:
            summary = await self._summarize(summarize, header + summary + "\n", summary, lines)
        return summary, through, window, goal

    def publish(self, summary, through, window, goal):
        with self._db:
            return bool(self._db.execute("""
                UPDATE tasks SET summary=?, through=?, window_index=window_index+1
                WHERE task=? AND window_index=? AND goal=?
            """, (summary, through, self.task_id, window, goal)).rowcount)

    async def compact_if_needed(self, summarize: Callable[[str], Awaitable[str]]) -> bool:
        """Roll over at 75% occupancy or after many small events.

        Process a backlog in bounded batches. No SQLite transaction is open
        during inference. New events stay beyond the checkpoint being saved.
        """
        changed = False
        newest = self._db.execute("SELECT max(id) FROM events WHERE task=?", (self.task_id,)).fetchone()[0]
        if newest is None:
            return False
        max_events = max(64, self._recent * 4)
        max_bytes = self._limit * 3 // 4
        while True:
            window, through, summary, goal = self._state()
            header = self._header(window, through, summary, goal)
            size = _size(header)
            batch = []
            for event in self._events(through, newest, newest_first=False):
                batch.append(event)
                size += _size(event[1])
                if len(batch) == 1 and self._recent:
                    continue
                if size >= max_bytes or len(batch) >= max_events:
                    break
            else:
                return changed
            # Reserve at most a quarter of the next window for the raw tail.
            keep = self._limit // 4
            for _ in range(min(self._recent, len(batch) - 1)):
                keep -= _size(batch[-1][1])
                if keep < 0:
                    break
                batch.pop()
            end = batch[-1][0]
            lines = "".join(line for _, line in batch)
            result = await self._summarize(summarize, header, summary, lines)
            if not self.publish(result, end, window, goal):
                return changed
            changed = True
