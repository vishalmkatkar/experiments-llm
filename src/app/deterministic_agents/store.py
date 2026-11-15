"""Artifact store: one namespace per step, append-only, content-addressed."""

import hashlib
import json
import threading


class ArtifactStore:
    def __init__(self) -> None:
        self._blobs: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def put(self, namespace: str, content: dict) -> str:
        data = json.dumps(content, sort_keys=True).encode()
        ref = f"{namespace}/{hashlib.sha256(data).hexdigest()[:12]}"
        with self._lock:
            self._blobs.setdefault(ref, data)  # same content, same ref; never replaced
        return ref

    def get(self, ref: str) -> dict:
        return json.loads(self._blobs[ref])

    def __contains__(self, ref: str) -> bool:
        return ref in self._blobs

    @staticmethod
    def step_of(ref: str) -> str:
        """The namespace is the step that wrote the artifact."""
        return ref.split("/", 1)[0]
