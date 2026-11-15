"""The deterministic shell: route → plan → freeze → execute ⟲ → write-up → verify ⟲ → finalize.

LLMs draft the plan, do the worker steps, write the answer and judge it. Code
decides everything else: which plan runs, step order, merge order, which step a
failure goes back to, when the budget is spent, and how the run ends.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import config, llm
from .plan import CONTRACTS, PlanError, catalog_plan, draft_plan, freeze, route
from .schemas import Check, Plan, Value, WorkerResult, WriteUp
from .verify import check_step, check_write_up, judge
from .workers import RunContext, run_step


class RunState(TypedDict, total=False):
    task: str
    ctx: RunContext
    path: str  # "catalog" or "planner"
    contracts: dict  # data rules for catalog plans; empty for planner plans
    plan: Plan
    plan_hash: str
    plan_error: str
    drafts: int
    results: dict[str, WorkerResult]
    todo: list[str]
    feedback: dict[str, str]
    failed: list[Check]  # step checks that failed with no retry left
    answer: str
    answer_attempts: int
    answer_feedback: str
    checks: list[Check]
    ending: str  # answer | partial | escalate
    reason: str
    next: str


def _log(state: RunState, line: str) -> None:
    state["ctx"].trace.append(line)


def _dependents(plan: Plan, ids: set[str]) -> set[str]:
    out = set(ids)
    for s in plan.steps:  # steps are in order, so one pass finds every dependent
        if out & set(s.depends_on):
            out.add(s.id)
    return out


def _inputs(plan: Plan, results: dict[str, WorkerResult], step_id: str) -> list[Value]:
    """Values from the step's dependencies, transitively, in step order."""
    by_id = {s.id: s for s in plan.steps}
    need, stack = set(), list(by_id[step_id].depends_on)
    while stack:
        d = stack.pop()
        if d not in need:
            need.add(d)
            stack.extend(by_id[d].depends_on)
    return [v for s in plan.steps if s.id in need and s.id in results for v in results[s.id].values]


def evidence(plan: Plan, results: dict[str, WorkerResult]) -> list[Value]:
    """Merge in plan order, never completion order. A later step's name wins."""
    merged: dict[str, Value] = {}
    for s in plan.steps:
        if s.id in results and results[s.id].status == "ok":
            for v in results[s.id].values:
                merged[v.name] = v
    return list(merged.values())


def _escalate(reason: str) -> dict:
    return {"ending": "escalate", "reason": reason, "next": "finalize"}


# --- nodes -------------------------------------------------------------------------

def route_node(state: RunState) -> dict:
    known = route(state["task"])
    if known:
        plan = catalog_plan(**known)
        _log(state, f"route: known task type {known['task_type']} ({known['team']}, {known['quarter']}) → catalog plan")
        return {"path": "catalog", "plan": plan, "contracts": CONTRACTS.get(known["task_type"], {}),
                "drafts": 0, "next": "freeze"}
    _log(state, "route: open-ended task → planner")
    return {"path": "planner", "contracts": {}, "drafts": 0, "plan_error": "", "next": "plan"}


def plan_node(state: RunState) -> dict:
    ctx = state["ctx"]
    try:
        plan = draft_plan(ctx.tape, ctx.budget, state["task"], state.get("plan_error", ""))
    except llm.BudgetExhausted as e:
        return _escalate(str(e))
    except Exception as e:  # unparseable plan: same treatment as an invalid one
        plan = None
        err = f"plan output was not valid: {str(e)[:200]}"
    drafts = state["drafts"] + 1
    if plan is None:
        _log(state, f"plan: draft {drafts} rejected: {err}")
        return {"drafts": drafts, "plan_error": err, "next": "plan" if drafts < config.MAX_PLAN_DRAFTS else "finalize",
                **({} if drafts < config.MAX_PLAN_DRAFTS else _escalate(f"no valid plan after {drafts} drafts"))}
    _log(state, f"plan: draft {drafts} with {len(plan.steps)} steps")
    return {"plan": plan, "drafts": drafts, "next": "freeze"}


def freeze_node(state: RunState) -> dict:
    plan = state["plan"]
    try:
        h = freeze(plan, state["ctx"].budget.calls_left)
    except PlanError as e:
        _log(state, f"freeze: rejected: {e}")
        if state["path"] == "planner" and state["drafts"] < config.MAX_PLAN_DRAFTS:
            return {"plan_error": str(e), "next": "plan"}
        return _escalate(f"invalid plan: {e}")
    for s in plan.steps:
        _log(state, f"   {s.id} [{s.worker}] {s.instruction[:90]}{'…' if len(s.instruction) > 90 else ''}"
                    + (f"  ← {', '.join(s.depends_on)}" if s.depends_on else ""))
    _log(state, f"freeze: plan {h}")
    return {"plan_hash": h, "results": {}, "todo": [s.id for s in plan.steps], "feedback": {}, "failed": [],
            "checks": [], "answer_attempts": 0, "answer_feedback": "", "next": "execute"}


def execute_node(state: RunState) -> dict:
    """Run the pending steps in waves: each wave holds the steps whose dependencies
    are done. Steps in a wave run in parallel; results are applied in step order."""
    ctx, plan = state["ctx"], state["plan"]
    results = dict(state["results"])
    todo = set(state["todo"])
    feedback = state["feedback"]
    checks = list(state["checks"])
    retry, failed = set(), list(state["failed"])
    for s in plan.steps:
        if s.id in todo:
            results.pop(s.id, None)
    try:
        while todo:
            wave = [s for s in plan.steps if s.id in todo and all(d in results for d in s.depends_on)]
            if not wave:
                break  # dependencies failed for good; the rest can't run
            for s in wave:
                ctx.attempts[s.id] = ctx.attempts.get(s.id, 0) + 1
            with ThreadPoolExecutor(max_workers=3) as pool:
                outs = list(pool.map(lambda s: run_step(ctx, s, _inputs(plan, results, s.id), feedback.get(s.id, "")), wave))
            for s, r in zip(wave, outs):  # step order, whatever finished first
                todo.discard(s.id)
                step_checks = check_step(ctx, s, r, _inputs(plan, results, s.id), state.get("contracts"))
                checks.extend(step_checks)
                bad = [c for c in step_checks if not c.ok]
                shown = ", ".join(f"{v.name}={v.value}" for v in r.values) or r.error
                _log(state, f"execute: {s.id} attempt {ctx.attempts[s.id]}: {r.status}: {shown[:140]}")
                for c in step_checks:
                    _log(state, f"   {'✓' if c.ok else '✗'} {c.name}: {c.detail}")
                if bad:
                    if ctx.attempts[s.id] < config.MAX_ATTEMPTS_PER_STEP:
                        retry.add(s.id)
                        feedback[s.id] = "; ".join(c.detail for c in bad)
                    else:
                        failed.extend(bad)
                else:
                    results[s.id] = r
            if retry:
                break  # retry the failing steps before running anything that depends on them
    except llm.BudgetExhausted as e:
        return {"results": results, "checks": checks, **_escalate(str(e))}

    if retry:
        rerun = _dependents(plan, retry)
        _log(state, f"retry: re-run {', '.join(sorted(rerun))} (only the failing step and what depends on it)")
        return {"results": results, "checks": checks, "feedback": feedback, "failed": failed,
                "todo": [s.id for s in plan.steps if s.id in rerun | todo], "next": "execute"}
    if failed or len(results) < len(plan.steps):
        return {"results": results, "checks": checks, "failed": failed, "ending": "partial",
                "reason": "; ".join(c.detail for c in failed) or "some steps could not run", "next": "finalize"}
    return {"results": results, "checks": checks, "failed": failed, "todo": [], "next": "write_up"}


WRITE_UP_SYSTEM = """You write the final answer from verified evidence values.
Use only the evidence. Every number you write must be one of the evidence values, written as given or rounded to
whole units; do not calculate new numbers such as differences or percentages. After each value, cite its name in
square brackets, e.g. "$1,800 [travel_cap]". Answer the question in two to four sentences and state the conclusion first."""


def write_up_node(state: RunState) -> dict:
    ctx = state["ctx"]
    values = evidence(state["plan"], state["results"])
    ev = "\n".join(f"- {v.name} = {v.value}" for v in values)
    fb = state.get("answer_feedback", "")
    user = f"Question: {state['task']}\n\nEvidence:\n{ev}" + (f"\n\nYour previous answer failed a check: {fb}\nFix that." if fb else "")
    try:
        out = llm.ask(ctx.tape, ctx.budget, WriteUp, WRITE_UP_SYSTEM, user, ctx.model)
    except llm.BudgetExhausted as e:
        return _escalate(str(e))
    except Exception as e:
        out = WriteUp(answer="")
        _log(state, f"write-up: output not valid: {str(e)[:120]}")
    _log(state, f"write-up: attempt {state['answer_attempts'] + 1}")
    return {"answer": out.answer, "answer_attempts": state["answer_attempts"] + 1, "next": "verify"}


def verify_node(state: RunState) -> dict:
    ctx = state["ctx"]
    values = evidence(state["plan"], state["results"])
    checks = check_write_up(state["answer"], values)
    try:
        if all(c.ok for c in checks):
            checks.append(judge(ctx, state["task"], values, state["answer"]))  # only after the code checks pass
    except llm.BudgetExhausted as e:
        return {"checks": state["checks"] + checks, **_escalate(str(e))}
    for c in checks:
        _log(state, f"verify: {'✓' if c.ok else '✗'} {c.name}: {c.detail}")
    bad = [c for c in checks if not c.ok]
    all_checks = state["checks"] + checks
    if not bad:
        return {"checks": all_checks, "ending": "answer", "reason": "every check passed", "next": "finalize"}
    if state["answer_attempts"] < config.MAX_ATTEMPTS_PER_STEP:
        _log(state, "retry: re-write the answer (the evidence passed its checks)")
        return {"checks": all_checks, "answer_feedback": "; ".join(c.detail for c in bad), "next": "write_up"}
    return {"checks": all_checks, "ending": "partial", "reason": "answer failed checks: " + "; ".join(c.detail for c in bad),
            "next": "finalize"}


def finalize_node(state: RunState) -> dict:
    """Every run ends here, in one of three states. A partial answer is rendered by
    code from verified values only."""
    ending = state.get("ending", "escalate")
    values = evidence(state["plan"], state["results"]) if state.get("plan") and state.get("results") else []
    if ending == "partial" and not values:
        reason = f"nothing could be verified: {state.get('reason', '')}"
        return {"ending": "escalate", "reason": reason,
                "answer": f"Escalated to a person: {reason}. The trace is attached."}
    if ending == "partial":
        lines = [f"- {v.name} = {v.value} [{v.name}]" for v in values]
        answer = "Partial answer. Verified values:\n" + "\n".join(lines) + f"\nNot verified: {state.get('reason', '')}"
        return {"answer": answer}
    if ending == "escalate":
        return {"answer": f"Escalated to a person: {state.get('reason', 'unknown')}. The trace is attached."}
    return {}


def _next(state: RunState) -> str:
    return state["next"]


def build_graph():
    g = StateGraph(RunState)
    for name, fn in [("route", route_node), ("plan", plan_node), ("freeze", freeze_node), ("execute", execute_node),
                     ("write_up", write_up_node), ("verify", verify_node), ("finalize", finalize_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", _next, ["plan", "freeze"])
    g.add_conditional_edges("plan", _next, ["plan", "freeze", "finalize"])
    g.add_conditional_edges("freeze", _next, ["plan", "execute", "finalize"])
    g.add_conditional_edges("execute", _next, ["execute", "write_up", "finalize"])
    g.add_conditional_edges("write_up", _next, ["verify", "finalize"])
    g.add_conditional_edges("verify", _next, ["write_up", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()


GRAPH = build_graph()


def decision_of(plan: Plan | None, results: dict[str, WorkerResult], ending: str) -> dict[str, Any]:
    """The typed outcome compared across reruns: the computed values and the ending."""
    if plan is None:
        return {"ending": ending}
    compute_ids = {s.id for s in plan.steps if s.worker == "compute"}
    vals = [v for v in evidence(plan, results) if (v.step_id in compute_ids or not compute_ids)
            and isinstance(v.value, (int, float))]
    return {"ending": ending, **{v.name: v.value for v in vals}}


def run(task: str, ctx: RunContext) -> dict:
    started = time.monotonic()
    out = GRAPH.invoke({"task": task, "ctx": ctx}, {"recursion_limit": 50})
    plan = out.get("plan") if out.get("plan_hash") else None
    return {
        "task": task,
        "path": out.get("path"),
        "plan_hash": out.get("plan_hash"),
        "plan": plan.model_dump() if plan else None,
        "ending": out["ending"],
        "reason": out.get("reason", ""),
        "answer": out.get("answer", ""),
        "decision": decision_of(plan, out.get("results", {}), out["ending"]),
        "checks": [c.model_dump() for c in out.get("checks", [])],
        "llm_calls": ctx.budget.used,
        "elapsed_s": round(time.monotonic() - started, 1),
        "trace": ctx.trace,
    }
