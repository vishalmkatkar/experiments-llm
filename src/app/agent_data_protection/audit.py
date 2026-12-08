"""The audit trail: tamper-evident, minimised, queryable.

Every gateway decision is one JSON line. Each line carries the hash of the line
before it, so editing or deleting an entry breaks the chain from that point on.
Arguments are masked before they are written: an audit store full of raw PII
becomes the largest copy of sensitive data in the company.

In production this lives in a separate account with WORM storage and its own
administrators; here it is a file the agent code can only append to.
"""

import hashlib
import json
import threading
import time
from pathlib import Path

from .guardrails import detect

GENESIS = "0" * 16
MASKED_FIELDS = ("args", "destination", "reason")  # payload fields; ids and versions stay readable


def mask(value):
    if isinstance(value, dict):
        return {k: mask(v) for k, v in value.items()}
    if isinstance(value, list):
        return [mask(v) for v in value]
    if isinstance(value, str):
        for cls, raw in detect(value):
            value = value.replace(raw, f"[{cls}:{hashlib.sha256(raw.encode()).hexdigest()[:8]}]")
    return value


def _hash(entry: dict) -> str:
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:16]


class AuditLog:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._last = GENESIS
        if path.exists():
            lines = path.read_text().splitlines()
            if lines:
                self._last = json.loads(lines[-1])["hash"]

    def write(self, **event) -> dict:
        with self._lock:
            event = {k: mask(v) if k in MASKED_FIELDS else v for k, v in event.items()}
            entry = {"ts": round(time.time(), 3), **event, "prev": self._last}
            entry["hash"] = _hash(entry)
            with self.path.open("a") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")
            self._last = entry["hash"]
            return entry


def verify(path: Path) -> tuple[bool, str]:
    prev, n = GENESIS, 0
    for n, line in enumerate(path.read_text().splitlines(), 1):
        entry = json.loads(line)
        claimed = entry.pop("hash")
        if entry["prev"] != prev:
            return False, f"line {n}: chain broken (prev does not match line {n - 1})"
        if _hash(entry) != claimed:
            return False, f"line {n}: contents changed after writing"
        prev = claimed
    return True, f"{n} entries, chain intact"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def query(path: Path, user: str | None = None, customer: str | None = None, rule: str | None = None) -> list[dict]:
    """The acceptance test: everything done for a user, every session that touched a customer,
    which policy rule and version allowed or denied an action."""
    out = []
    for e in load(path):
        if user and e.get("user") != user:
            continue
        if customer and customer not in json.dumps(e.get("resource", {})) + json.dumps(e.get("args", {})):
            continue
        if rule and e.get("rule") != rule:
            continue
        out.append(e)
    return out
