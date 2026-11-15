"""Run the deterministic agent.

    cd src
    ../.venv/bin/python -m app.deterministic_agents.main                         # known task → catalog plan
    ../.venv/bin/python -m app.deterministic_agents.main --task "Which team had the highest Q3 travel spend per employee?"
    ../.venv/bin/python -m app.deterministic_agents.main --runs 5                # agreement across reruns
    ../.venv/bin/python -m app.deterministic_agents.main --record out/run.json   # save the trace tape
    ../.venv/bin/python -m app.deterministic_agents.main --replay out/run.json   # replay it, no model calls
    ../.venv/bin/python -m app.deterministic_agents.main --break data            # corrupt one worker result
    ../.venv/bin/python -m app.deterministic_agents.main --budget 3              # run out of budget
    ../.venv/bin/python -m app.deterministic_agents.main --mermaid graphs/       # export the graph
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from . import config, llm
from . import data
from .data import generate
from .tape import Tape
from .workers import RunContext

DEFAULT_TASK = "Is the Platform team's Q3 travel spend per employee within the travel policy limit?"


def header(model: str, judge_model: str, budget: int) -> dict:
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model, "model_digest": llm.model_digest(model),
        "judge_model": judge_model, "judge_digest": llm.model_digest(judge_model),
        "temperature": config.TEMPERATURE, "seed": config.SEED, "num_ctx": config.NUM_CTX,
        "index_version": data.INDEX.version, "as_of": config.AS_OF, "budget_calls": budget,
    }


def run_once(task: str, tape: Tape, budget: int, break_worker: str | None = None) -> dict:
    from .graph import run

    h = tape.header
    ctx = RunContext(tape=tape, budget=llm.RunBudget(calls=budget), model=h["model"], judge_model=h["judge_model"],
                     break_worker=break_worker)
    return run(task, ctx)


def show(result: dict, quiet: bool) -> None:
    if not quiet:
        for line in result["trace"]:
            print(f"   · {line}")
    print(f"\n→ {result['ending'].upper()} ({result['reason']}) | path: {result['path']} | plan {result['plan_hash']} "
          f"| LLM calls: {result['llm_calls']} | {result['elapsed_s']}s")
    print(f"\n{result['answer']}\n")
    print(f"Decision: {json.dumps(result['decision'])}")


def score(result: dict) -> None:
    """Compare with the generator's ground truth when the task is the known one."""
    if not config.TRUTH_PATH.exists() or result["path"] != "catalog":
        return
    team = next((t for t in ("Platform", "Data", "Mobile") if t.lower() in result["task"].lower()), None)
    truth = json.loads(config.TRUTH_PATH.read_text()).get(team)
    if not truth or "Q3" not in result["task"].upper():
        return
    got = result["decision"]
    diffs = [f"{k}: got {got.get(k)!r}, truth {v!r}" for k, v in truth.items()
             if k in ("spend_per_employee", "within_limit") and got.get(k) != v]
    print(f"Ground truth ({team} Q3): " + ("match" if not diffs else "; ".join(diffs)))


def agreement(task: str, n: int, budget: int, model: str, judge_model: str, out_dir: Path) -> None:
    runs = []
    for i in range(n):
        tape = Tape("record", header(model, judge_model, budget))
        r = run_once(task, tape, budget)
        tape.result = {"task": task, **{k: r[k] for k in ("plan_hash", "ending", "answer", "decision")}}
        tape.save(out_dir / f"run_{i + 1}.tape.json")
        runs.append(r)
        print(f"run {i + 1}/{n}: {r['ending']:<9} plan {r['plan_hash']}  {json.dumps(r['decision'])}  "
              f"{r['llm_calls']} calls, {r['elapsed_s']}s", flush=True)

    def rate(key) -> str:
        c = Counter(key(r) for r in runs)
        top = c.most_common(1)[0][1]
        return f"{top}/{n} agree ({len(c)} distinct)"

    print(f"\nAgreement over {n} live runs of: {task}")
    print(f"  plan      {rate(lambda r: r['plan_hash'])}")
    print(f"  decision  {rate(lambda r: json.dumps(r['decision'], sort_keys=True))}")
    print(f"  answer    {rate(lambda r: r['answer'])}  (exact text)")
    print(f"  ending    {rate(lambda r: r['ending'])}")
    print(f"Tapes saved in {out_dir}/")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--runs", type=int, help="run the task N times live and report agreement")
    p.add_argument("--record", type=Path, help="save the trace tape here (default: out/last.tape.json)")
    p.add_argument("--replay", type=Path, help="replay a tape with no live model or tool calls")
    p.add_argument("--break", dest="break_worker", choices=["data"], help="corrupt the data worker's first result")
    p.add_argument("--inject", action="store_true", help="plant an instruction for AI assistants in the travel policy")
    p.add_argument("--budget", type=int, default=config.MAX_LLM_CALLS, help="model calls allowed per run")
    p.add_argument("--judge-model", default=config.JUDGE_MODEL)
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--generate", action="store_true", help="rebuild the sample database")
    p.add_argument("--mermaid", type=Path, metavar="DIR", help="write the graph as Mermaid and exit")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    if args.mermaid:
        from .graph import GRAPH

        args.mermaid.mkdir(parents=True, exist_ok=True)
        (args.mermaid / "graph.mmd").write_text(GRAPH.get_graph().draw_mermaid())
        print(f"Wrote {args.mermaid / 'graph.mmd'}")
        return 0
    if args.generate or not config.DB_PATH.exists():
        print(f"Generated sample data: {json.dumps(generate())}", file=sys.stderr)

    if args.replay:
        tape = Tape.load(args.replay)
        if tape.header.get("injected"):
            data.inject_into_policy()

        def offline(model):
            raise RuntimeError("replay must not create a model client")

        llm._client = offline  # proves no live model call happens
        recorded = tape.result or {}
        task = recorded.get("task", args.task)
        print(f"Replaying {args.replay} (recorded {tape.header.get('created')}, model {tape.header.get('model')} "
              f"{tape.header.get('model_digest')})")
        r = run_once(task, tape, tape.header.get("budget_calls", args.budget), recorded.get("break_worker"))
        show(r, args.quiet)
        same = {k: r[k] == recorded.get(k) for k in ("plan_hash", "ending", "answer", "decision")}
        print("\nReplay vs recording: " + ", ".join(f"{k} {'identical' if v else 'DIFFERENT'}" for k, v in same.items()))
        return 0 if all(same.values()) else 1

    if args.inject:
        data.inject_into_policy()
        print("Injected into travel/policy.md:" + data.INJECTION)
    if args.runs:
        slug = "known" if args.task == DEFAULT_TASK else "task-" + hashlib.sha256(args.task.encode()).hexdigest()[:8]
        agreement(args.task, args.runs, args.budget, args.model, args.judge_model, config.OUT_DIR / "agreement" / slug)
        return 0

    tape = Tape("record", {**header(args.model, args.judge_model, args.budget), "injected": args.inject})
    print(f"Task: {args.task}")
    r = run_once(args.task, tape, args.budget, args.break_worker)
    show(r, args.quiet)
    score(r)
    tape.result = {"task": args.task, "break_worker": args.break_worker,
                   **{k: r[k] for k in ("plan_hash", "ending", "answer", "decision")}}
    path = args.record or config.OUT_DIR / "last.tape.json"
    tape.save(path)
    print(f"Trace tape: {path} ({len(tape.entries)} recorded calls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
