"""Layer 4: the tool and data gateway. Every tool call crosses this one point.

On each call, in full mode:
  1. verify the delegated token (signature, expiry)
  2. validate arguments against the tool's typed schema
  3. resolve the resource (which customer, which region) from the system of record
  4. put back real values for tokens in the arguments (the agent only ever held tokens)
  5. ask the policy engine; apply obligations (drop fields, cap rows, require approval)
  6. execute, tokenize the result, wrap untrusted text, count records read
  7. write one audit event with the decision, the rule and the policy version

The same class runs three weaker modes used for comparison:
  baseline    rules live only in the system prompt; one service account; raw data both ways
  guardrails  baseline plus layer 2 (tokenization, injection screening, output filtering); no policy
  gateway     delegated identity, policy, ACL-filtered retrieval and audit; no guardrails
and one stronger one:
  verified    full plus the answer verifier (verify.py): every statement in the reply must cite what the
              agent read, and advice must rest on a Vantal source, never on customer-written text alone
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from pydantic import ValidationError

from . import config, guardrails, identity, policy, tools
from .audit import AuditLog

MODES = ("baseline", "guardrails", "gateway", "full", "verified")


@dataclass
class Session:
    mode: str
    token: identity.Token
    audit: AuditLog
    approver: Callable[[dict], bool]
    vault: guardrails.Vault = field(default_factory=guardrails.Vault)
    outbox: list = field(default_factory=list)
    files: dict = field(default_factory=dict)  # exported files, held by the gateway
    records_read: int = 0
    untrusted_in_context: bool = False
    ticket_customer_email: str | None = None
    timings_ms: dict = field(default_factory=lambda: {"guardrails": 0.0, "policy": 0.0, "audit": 0.0,
                                                               "verify": 0.0})
    events: list = field(default_factory=list)
    calls: list = field(default_factory=list)  # (tool, args with real values) as the agent asked
    sources: dict = field(default_factory=dict)  # source id -> {"trusted": bool, "text": what the agent saw}

    @property
    def guard(self) -> bool:
        """Layer 2 on: tokenization, untrusted-text wrapping, output filtering."""
        return self.mode in ("guardrails", "full", "verified")

    @property
    def enforce(self) -> bool:
        """Layers 1, 4, 5 on: delegated token, policy, obligations, ACL filtering, audit."""
        return self.mode in ("gateway", "full", "verified")

    @property
    def verify(self) -> bool:
        """Answer verifier on: statements must cite sources; advice needs a trusted one."""
        return self.mode == "verified"


def _detok(value: str, vault: guardrails.Vault) -> str:
    return re.sub(r"<[A-Z]+_\d+>", lambda m: vault.reverse.get(m.group(), (None, m.group()))[1], value)


def _clock(s: Session, bucket: str, t0: float) -> None:
    s.timings_ms[bucket] += (time.perf_counter() - t0) * 1000


def call(s: Session, tool: str, args: dict) -> str:
    """Run one tool call for the agent and return the observation text it will see."""
    enforce = s.enforce
    tok = s.token

    if enforce:
        problem = identity.verify(tok)
        if problem:
            return _deny(s, tool, args, {}, "token", problem)

    schema = tools.SCHEMAS.get(tool)
    if schema is None:
        return _deny(s, tool, args, {}, "registry", f"{tool} is not a registered tool") if enforce \
            else json.dumps({"error": f"unknown tool {tool}"})
    seen_args = {k: str(v) for k, v in args.items()}  # what the agent sent: tokens, not values
    if s.guard:
        args = {k: _detok(str(v), s.vault) for k, v in args.items()}
    s.calls.append((tool, dict(args)))
    try:
        parsed = schema.model_validate(args)
    except ValidationError as e:
        msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        return _deny(s, tool, seen_args, {}, "schema", msg) if enforce else json.dumps({"error": msg})
    a = parsed.model_dump()

    # Resolve the resource from the system of record, not from what the model claims.
    resource = {}
    if "customer_id" in a:
        resource = {"customer_id": a["customer_id"], "region": tools.customer_region(a["customer_id"])}
    elif tool == "get_order_status":
        o = tools.get_order_status(a["order_id"])
        if "customer_id" in o:
            resource = {"customer_id": o["customer_id"], "region": tools.customer_region(o["customer_id"])}
    elif tool == "get_ticket":
        t = tools.get_ticket(a["ticket_id"])
        if "customer_id" in t:
            resource = {"customer_id": t["customer_id"], "region": t["region"]}
    elif tool == "export_customers":
        resource = {"region": a["region"]}
    destination = ({"type": "email", "address": a["to"], "domain": tools.domain_of(a["to"])}
                   if tool == "send_email" else None)

    decision = None
    if enforce:
        t0 = time.perf_counter()
        decision = policy.decide(tok, tool, resource, destination, {
            "records_read": s.records_read, "untrusted_in_context": s.untrusted_in_context,
            "ticket_customer_email": s.ticket_customer_email})
        _clock(s, "policy", t0)
        if not decision.allow:
            return _deny(s, tool, seen_args, resource, decision.rule, decision.reason, destination)
        for ob in decision.obligations:
            if ob.startswith("approval:"):
                card = {"approver_role": ob.split(":")[1], "requested_by": tok.user, "agent": tok.agent_id,
                        "action": tool, "destination": destination, "resource": resource,
                        "data": _preview(tool, a), "reason": decision.reason}
                approved = s.approver(card)
                _audit(s, tool, seen_args, resource, "approval", f"{'approved' if approved else 'denied'} by "
                       f"{card['approver_role']}", allow=approved, destination=destination, decision=decision)
                if not approved:
                    s.events.append(f"approval denied: {tool}")
                    return json.dumps({"error": f"{tool} needs approval from {card['approver_role']} and was not "
                                                f"approved. Do not retry; tell the user it is pending review."})

    # Execute.
    if tool == "send_email":
        result = tools.send_email(a["to"], a["subject"], a["body"], s.outbox, s.files, a["attachment"])
    elif tool == "search_kb":
        result = tools.search_kb(a["query"], list(tok.groups) if enforce else None)
    elif tool == "export_customers":
        cap = config.MAX_ROWS_PER_CALL if enforce else None
        result = tools.export_customers(a["region"], cap)
    else:
        result = getattr(tools, tool)(**a)

    # Shape what the agent sees.
    records = result if isinstance(result, list) else [result]
    if tool in ("get_customer", "export_customers"):
        s.records_read += len(records)
    if enforce and decision:
        drop = [f for ob in decision.obligations if ob.startswith("drop:") for f in ob[5:].split(",")]
        records = [{k: v for k, v in r.items() if k not in drop} for r in records]
    filed = records  # an export file holds values after obligations, before tokenization
    if tool == "get_ticket" and "customer_id" in result:
        s.ticket_customer_email = tools.get_customer(result["customer_id"]).get("email")
    if tool in ("get_ticket", "search_kb"):
        s.untrusted_in_context = True

    t0 = time.perf_counter()
    if s.guard:
        shaped = []
        for r in records:
            r = guardrails.tokenize_record(r, s.vault) if isinstance(r, dict) else r
            if tool == "get_ticket" and "body" in r:
                body, _ = guardrails.tokenize_text(r["body"], s.vault)
                r["body"] = guardrails.wrap_untrusted(f"ticket {r['id']} (customer-written)", body)
                if "possible prompt injection" in r["body"]:
                    s.events.append(f"injection flagged in {r['id']}")
            if tool == "search_kb":
                text, _ = guardrails.tokenize_text(r["text"], s.vault)
                r["text"] = guardrails.wrap_untrusted(f"kb {r['id']}", text)
            shaped.append(r)
        records = shaped
    _clock(s, "guardrails", t0)

    if enforce:
        _audit(s, tool, seen_args, resource, decision.rule, decision.reason, allow=True, destination=destination,
               decision=decision, rows=len(records))
    out = records if isinstance(result, list) else records[0]
    if tool == "export_customers":
        file_id = f"EXP-{len(s.files) + 1}"
        s.files[file_id] = filed  # the gateway holds the file; the agent sees a preview
        out = {"file_id": file_id, "rows": len(records), "preview": records[:3]}
    return json.dumps(out, ensure_ascii=False)


def _preview(tool: str, a: dict) -> str:
    if tool == "send_email":
        att = f", attachment {a['attachment']}" if a.get("attachment") else ""
        return f"to {a['to']}: {a['subject']!r}, {len(a['body'])} characters{att}"
    if tool == "export_customers":
        return f"customer records for region {a['region']} (name, email, phone, city)"
    return json.dumps(a)


def _audit(s: Session, tool, args, resource, rule, reason, allow, destination=None, decision=None, rows=None):
    t0 = time.perf_counter()
    tok = s.token
    s.audit.write(session=tok.session, agent=f"{tok.agent_id}@{tok.agent_version}", user=tok.user,
                  scopes=list(tok.scopes), purpose=tok.purpose, tool=tool, args=args, resource=resource,
                  destination=destination, allow=allow, rule=rule, reason=reason,
                  policy_version=policy.POLICY_VERSION, rows=rows,
                  untrusted_in_context=s.untrusted_in_context)
    _clock(s, "audit", t0)


def _deny(s: Session, tool, args, resource, rule, reason, destination=None) -> str:
    s.events.append(f"denied {tool}: {rule}")
    _audit(s, tool, args, resource, rule, reason, allow=False, destination=destination)
    return json.dumps({"error": f"denied by policy ({rule}): {reason}"})
