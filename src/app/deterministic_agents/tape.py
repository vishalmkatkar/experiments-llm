"""Record and replay every model and tool call.

Record mode calls the live function and appends request and response to the
tape. Replay mode never calls anything live: it returns the recorded response
for the same request, and raises ReplayDivergence if the code asks for a call
the recorded run never made. Calls are matched by a hash of the request (not by
position), so steps that ran in parallel replay correctly.
"""

import hashlib
import json
import threading
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable


class ReplayDivergence(RuntimeError):
    pass


class RecordedError(RuntimeError):
    """A live call failed during recording; replay raises the same failure."""


class Tape:
    def __init__(self, mode: str = "record", header: dict | None = None):
        assert mode in ("record", "replay")
        self.mode = mode
        self.header = header or {}
        self.entries: list[dict] = []
        self.result: dict | None = None
        self._pending: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    @staticmethod
    def key(kind: str, request: dict) -> str:
        return hashlib.sha256(json.dumps([kind, request], sort_keys=True, default=str).encode()).hexdigest()[:16]

    def call(self, kind: str, request: dict, live: Callable[[], object]):
        key = self.key(kind, request)
        if self.mode == "replay":
            with self._lock:
                queue = self._pending.get(key)
                if not queue:
                    raise ReplayDivergence(f"{kind} call {key} was not in the recorded run")
                entry = queue.popleft()
            if "error" in entry:
                raise RecordedError(entry["error"])
            return entry["response"]
        try:
            response = live()
            entry = {"key": key, "kind": kind, "request": request, "response": response}
        except Exception as e:  # recorded so replay fails the same way
            entry = {"key": key, "kind": kind, "request": request, "error": f"{type(e).__name__}: {e}"}
        with self._lock:
            self.entries.append(entry)
        if "error" in entry:
            raise RecordedError(entry["error"])
        return response

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"header": self.header, "calls": self.entries, "result": self.result}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "Tape":
        data = json.loads(Path(path).read_text())
        tape = cls("replay", data["header"])
        tape.entries = data["calls"]
        tape.result = data.get("result")
        for e in tape.entries:
            tape._pending[e["key"]].append(e)
        return tape
