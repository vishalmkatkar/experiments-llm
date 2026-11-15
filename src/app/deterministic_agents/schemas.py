"""Typed hand-offs. Every LLM step returns one of these, checked at the boundary."""

from typing import Literal

from pydantic import BaseModel, Field

Worker = Literal["search", "data", "compute"]


# --- Plan ---------------------------------------------------------------------------

class Step(BaseModel):
    id: str = Field(description="Step id: s1, s2, ... in execution order")
    worker: Worker = Field(description="search: find facts in policy documents; data: SQL over the expenses database; compute: arithmetic over earlier values")
    instruction: str = Field(description="What this step must produce, naming each output value in snake_case")
    depends_on: list[str] = Field(default_factory=list, description="Ids of earlier steps whose values this step needs")


class Plan(BaseModel):
    steps: list[Step] = Field(description="Between 1 and 6 steps")


# --- Worker outputs (what the LLM returns) ------------------------------------------

class Fact(BaseModel):
    name: str = Field(description="snake_case name for the value, e.g. travel_cap")
    # Copied, not interpreted: asked for "the value", the model once returned "math(1800, ...)".
    value: str = Field(description="Copied word for word from the quote: for an amount, the amount as printed (e.g. $1,800); for a rule, the words that state it")
    doc_id: str = Field(description="The doc_id of the passage it comes from")
    quote: str = Field(description="The sentence from the passage that states it, copied exactly")


class SearchOut(BaseModel):
    facts: list[Fact]


class NamedQuery(BaseModel):
    name: str = Field(description="snake_case name of the value this query returns")
    sql: str = Field(description="One SQLite SELECT statement returning exactly one row with one numeric column")


class DataOut(BaseModel):
    queries: list[NamedQuery]


class Assignment(BaseModel):
    name: str = Field(description="snake_case name of the result")
    expression: str = Field(description="Arithmetic or comparison over existing value names, e.g. round(a / b, 2) or x <= y")


class ComputeOut(BaseModel):
    assignments: list[Assignment]


class WriteUp(BaseModel):
    answer: str = Field(description="The answer, citing each value's name in square brackets, e.g. [travel_cap]")


class JudgeOut(BaseModel):
    ok: bool = Field(description="True if the answer addresses the question and follows from the evidence")
    problem: str = Field(description="What is wrong, or empty string if ok")


# --- Results (what code passes on) ---------------------------------------------------

class Value(BaseModel):
    name: str
    value: float | bool | str
    step_id: str
    ref: str  # artifact reference; its namespace is the step


class WorkerResult(BaseModel):
    step_id: str
    status: Literal["ok", "empty", "error"]
    values: list[Value] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    error: str = ""


class Check(BaseModel):
    name: str
    ok: bool
    detail: str
    step_id: str  # where a failure is sent back to: a plan step, or "write_up"
