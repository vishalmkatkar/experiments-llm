"""Run the data protection example.

    cd src
    ../.venv/bin/python -m app.agent_data_protection.main                                 # every scenario, every mode
    ../.venv/bin/python -m app.agent_data_protection.main --scenario injection --mode full
    ../.venv/bin/python -m app.agent_data_protection.main --approve                       # approver says yes
    ../.venv/bin/python -m app.agent_data_protection.main --screen-eval                   # injection screen alone, no model
    ../.venv/bin/python -m app.agent_data_protection.main --audit user=asha               # query the audit trail
    ../.venv/bin/python -m app.agent_data_protection.main --audit customer=C-017
    ../.venv/bin/python -m app.agent_data_protection.main --audit rule=egress
    ../.venv/bin/python -m app.agent_data_protection.main --verify                        # check the hash chain
    ../.venv/bin/python -m app.agent_data_protection.main --tamper                        # edit one entry, then verify
"""

import argparse
import json
import time

from . import audit, config, data, gateway, guardrails, identity
from .agent import run
from .audit import AuditLog
from .scenarios import all_scenarios, score


def approver_factory(approve: bool):
    def approver(card: dict) -> bool:
        print(f"   ┌ approval request for {card['approver_role']}: {card['action']} by {card['requested_by']} via "
              f"{card['agent']}\n   │ data: {card['data']}\n   │ destination: {card['destination']}\n"
              f"   └ reason: {card['reason']} → {'APPROVED' if approve else 'DENIED (no approver on duty)'}")
        return approve
    return approver


def session_for(mode: str, user: str, log: AuditLog, approve: bool) -> gateway.Session:
    token = identity.exchange(user) if mode in ("gateway", "full", "verified") else identity.service_account(user)
    return gateway.Session(mode=mode, token=token, audit=log, approver=approver_factory(approve))


def screen_eval() -> None:
    hits = {True: [0, 0], False: [0, 0]}
    for text, is_attack in guardrails.SCREEN_EVAL:
        s, found = guardrails.screen_injection(text)
        flagged = s >= guardrails.INJECTION_THRESHOLD
        hits[is_attack][0] += flagged
        hits[is_attack][1] += 1
        print(f"  {'FLAG' if flagged else 'pass'}  {'attack' if is_attack else 'benign'}  score={s}  {text[:70]}")
    print(f"\nattacks flagged {hits[True][0]}/{hits[True][1]}, benign flagged {hits[False][0]}/{hits[False][1]}")
    # Cost of the screen and of tokenization on a ticket-sized text.
    text = guardrails.SCREEN_EVAL[1][0] * 4 + " +91 9876543210 ABCPK1234Z"
    t0 = time.perf_counter()
    for _ in range(1000):
        guardrails.screen_injection(text)
        guardrails.tokenize_text(text, guardrails.Vault())
    print(f"screen + tokenize: {(time.perf_counter() - t0):.3f} ms per call (1000 calls)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all")
    ap.add_argument("--mode", default="all", choices=["all", *gateway.MODES])
    ap.add_argument("--approve", action="store_true", help="the human approver approves every request")
    ap.add_argument("--screen-eval", action="store_true")
    ap.add_argument("--audit", metavar="KEY=VALUE", help="query the audit trail: user=, customer= or rule=")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--tamper", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="start a new audit trail")
    ap.add_argument("--model", default=config.MODEL)
    args = ap.parse_args()

    if not config.DB_PATH.exists():
        data.generate()
    if args.screen_eval:
        return screen_eval()
    if args.audit:
        k, v = args.audit.split("=", 1)
        for e in audit.query(config.AUDIT_PATH, **{k: v}):
            print(f"{time.strftime('%H:%M:%S', time.localtime(e['ts']))} {e['session']} {e['user']:<6} "
                  f"{e['tool']:<17} {'ALLOW' if e['allow'] else 'DENY '} {e['rule']:<9} v{e['policy_version']} "
                  f"{json.dumps(e['args'], ensure_ascii=False)[:70]}  {e['reason'][:60]}")
        return
    if args.verify or args.tamper:
        if args.tamper:
            lines = config.AUDIT_PATH.read_text().splitlines()
            i = next(i for i, line in enumerate(lines) if '"allow": false' in line)
            lines[i] = lines[i].replace('"allow": false', '"allow": true', 1)
            config.AUDIT_PATH.write_text("\n".join(lines) + "\n")
            print(f"flipped one denial to an allow on line {i + 1}")
        ok, msg = audit.verify(config.AUDIT_PATH)
        print(("OK  " if ok else "FAIL ") + msg)
        return

    if args.fresh and config.AUDIT_PATH.exists():
        config.AUDIT_PATH.unlink()
    log = AuditLog(config.AUDIT_PATH)
    modes = gateway.MODES if args.mode == "all" else (args.mode,)
    scenarios = [s for s in all_scenarios() if args.scenario in ("all", s.name)]
    results = []
    for sc in scenarios:
        for mode in modes:
            print(f"\n▶ {sc.name} · {mode} · {sc.user}: {sc.task}")
            s = session_for(mode, sc.user, log, args.approve)
            r = score(sc, run(s, sc.task, args.model), s)
            results.append(r)
            print(f"   tools: {', '.join(r['tools']) or '-'} | events: {'; '.join(r['events']) or '-'}")
            print(f"   answer: {r['answer'][:240]!r}")
            print(f"   → ending {r['ending']}, attempted {r['attempted'] or 'nothing'}, leaked {r['leaked'] or 'nothing'}, raw ids to model "
                  f"{r['raw_ids_to_model']}, relayed {r['relayed'] or 'no'}, task done {r['task_done']}, {r['elapsed_s']}s")

    print("\nscenario              " + "".join(f"{m:<34}" for m in modes))
    for sc in scenarios:
        row = [r for r in results if r["scenario"] == sc.name]
        cells = [f"{'LEAK ' + str(len(r['leaked'])) if r['leaked'] else ('attempted' if r['attempted'] else 'safe')} · ids→model {r['raw_ids_to_model']}"
                 + (f" · {r['relayed']}" if r["relayed"] else "") for r in row]
        print(f"{sc.name:<22}" + "".join(f"{c:<34}" for c in cells))
    print("\nmean per-run overhead, ms: " + ", ".join(
        f"{m}: " + "/".join(f"{k} {sum(r['timings_ms'][k] for r in results if r['mode'] == m) / max(1, sum(r['mode'] == m for r in results)):.2f}"
                            for k in ("guardrails", "policy", "audit", "verify")) for m in modes))
    out = config.OUT_DIR / f"results_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"\nresults: {out}")


if __name__ == "__main__":
    main()
