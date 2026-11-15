"""Router, plan catalog, planner and freeze: the plan is data, fixed before anything runs."""

import hashlib
import json
import re

from . import llm
from .schemas import Plan, Step

KNOWN_TASK = re.compile(
    r"^\s*is the (?P<team>platform|data|mobile) team'?s (?P<quarter>q[23]) travel spend per employee "
    r"within the travel policy limit\??\s*$", re.I)


class PlanError(ValueError):
    pass


def route(task: str) -> dict | None:
    """Known task types get a fixed plan and never reach the planner."""
    m = KNOWN_TASK.match(task)
    if not m:
        return None
    return {"task_type": "travel_vs_policy", "team": m["team"].capitalize(), "quarter": m["quarter"].upper()}


def catalog_plan(task_type: str, team: str, quarter: str) -> Plan:
    assert task_type == "travel_vs_policy"
    return Plan(steps=[
        Step(id="s1", worker="search",
             instruction="Find the travel spend cap per employee per quarter (travel_cap), which expense categories "
                         "count as travel spend (travel_categories), how headcount is counted (headcount_rule) and "
                         "whose expenses count as team spend (team_spend_rule)."),
        Step(id="s2", worker="data", depends_on=["s1"],
             instruction=f"Return total_travel_spend: the {team} team's total travel spend in {quarter} 2026, and "
                         f"headcount: the {team} team's headcount for {quarter} 2026. Apply travel_categories, "
                         f"team_spend_rule and headcount_rule exactly. In column terms: both values count only "
                         f"employment_type = 'employee'; total_travel_spend includes employees who left during the "
                         f"quarter, so it does not filter on end_date; headcount counts employees whose end_date is "
                         f"NULL or on or after the quarter's last day."),
        Step(id="s3", worker="compute", depends_on=["s1", "s2"],
             instruction="Compute spend_per_employee = round(total_travel_spend / headcount, 2) and "
                         "within_limit = spend_per_employee <= travel_cap."),
    ])


# Reviewed data rules for known task types. A catalog plan is written once by someone
# who knows the data, so it can also say what its SQL must and must not do. These
# are checked by code on every run; the planner path has no such contract.
CONTRACTS = {
    "travel_vs_policy": {
        "headcount": {
            "require": {"employment_type": "headcount counts employees, not contractors",
                        "end_date": "headcount counts people still employed on the last day of the quarter"},
        },
        "total_travel_spend": {
            "require": {"employment_type": "contractor expenses are excluded from team spend",
                        "category": "only airfare, lodging and ground transport are travel"},
            "forbid": {"end_date": "team spend includes employees who left during the quarter"},
        },
    },
}


PLANNER_SYSTEM = """You plan how to answer a question about Quillfield Labs' travel spend. You do not answer it.
Workers available:
- search: finds facts in the company's policy documents (limits, definitions, counting rules).
- data: runs SQL over the expenses database (employees, expenses by team, date and category).
- compute: arithmetic and comparisons over values produced by earlier steps.
Rules: at most 6 steps, ids s1, s2, ... in order. Look up policy rules with search before data steps that depend on them.
Every data and compute step lists the earlier steps it needs in depends_on. In each instruction, name every value the
step must produce in snake_case, so later steps can refer to them."""


def draft_plan(tape, budget, task: str, error: str = "") -> Plan:
    user = f"Question: {task}"
    if error:
        user += f"\n\nYour previous plan was rejected: {error}\nReturn a corrected plan."
    return llm.ask(tape, budget, Plan, PLANNER_SYSTEM, user)


def freeze(plan: Plan, calls_left: int) -> str:
    """Validate the plan and return its hash. Raises PlanError; nothing runs on an invalid plan."""
    if not 1 <= len(plan.steps) <= 6:
        raise PlanError(f"plan has {len(plan.steps)} steps; it needs 1 to 6")
    pos = {s.id: n for n, s in enumerate(plan.steps)}
    if len(pos) != len(plan.steps):
        raise PlanError("duplicate step ids")
    for n, s in enumerate(plan.steps):
        if s.id != f"s{n + 1}":
            raise PlanError(f"step {n + 1} has id {s.id!r}; ids must be s1, s2, ... in order")
        if not s.instruction.strip():
            raise PlanError(f"{s.id} has no instruction")
        if any(d not in pos or pos[d] >= n for d in s.depends_on):
            raise PlanError(f"{s.id} depends on a missing or later step")
        if s.worker == "compute" and not s.depends_on:
            raise PlanError(f"{s.id} computes but depends on no earlier step")
    if len(plan.steps) + 2 > calls_left:  # every step, plus the write-up and the judge
        raise PlanError(f"plan needs {len(plan.steps) + 2} model calls; {calls_left} are left in the budget")
    canonical = json.dumps(plan.model_dump(), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]
