"""Model calls: temperature 0, fixed seed, typed output, charged to the run budget,
and routed through the tape. In replay mode no model client is ever created."""

import json
import threading
import time
import urllib.request
from typing import TypeVar

from pydantic import BaseModel

from . import config
from .tape import Tape

T = TypeVar("T", bound=BaseModel)


class BudgetExhausted(RuntimeError):
    pass


class RunBudget:
    def __init__(self, calls: int = config.MAX_LLM_CALLS, seconds: float = config.MAX_SECONDS):
        self.calls_left = calls
        self.limit = calls
        self.seconds = seconds
        self.started = time.monotonic()
        self._lock = threading.Lock()

    def spend(self, n: int = 1) -> None:
        with self._lock:
            if self.calls_left < n:
                raise BudgetExhausted(f"all {self.limit} model calls used")
            if time.monotonic() - self.started > self.seconds:
                raise BudgetExhausted(f"run exceeded {self.seconds:.0f}s")
            self.calls_left -= n

    @property
    def used(self) -> int:
        return self.limit - self.calls_left


_clients: dict[str, object] = {}


def _client(model: str):
    if model not in _clients:
        from langchain_ollama import ChatOllama

        _clients[model] = ChatOllama(model=model, base_url=config.OLLAMA_URL, temperature=config.TEMPERATURE,
                                     seed=config.SEED, num_ctx=config.NUM_CTX, num_predict=config.MAX_OUTPUT_TOKENS,
                                     client_kwargs={"timeout": config.CALL_TIMEOUT_S})
    return _clients[model]


def ask(tape: Tape, budget: RunBudget, schema: type[T], system: str, user: str, model: str = config.MODEL) -> T:
    budget.spend()  # charged in replay too, so a replay takes the same path
    request = {"model": model, "temperature": config.TEMPERATURE, "seed": config.SEED, "num_ctx": config.NUM_CTX,
               "num_predict": config.MAX_OUTPUT_TOKENS, "schema": schema.__name__, "system": system, "user": user}

    def live():
        from langchain_core.messages import HumanMessage, SystemMessage

        out = _client(model).with_structured_output(schema, include_raw=True).invoke(
            [SystemMessage(system), HumanMessage(user)])
        if out["parsed"] is None:
            raise ValueError(f"output did not match {schema.__name__}: {out['parsing_error']}")
        return out["parsed"].model_dump()

    return schema.model_validate(tape.call("llm", request, live))


def model_digest(model: str) -> str:
    """The exact model build, recorded in the trace header (empty if unavailable)."""
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_URL}/api/tags", timeout=5) as r:
            for m in json.load(r).get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    return m.get("digest", "")[:12]
    except Exception:
        pass
    return ""
