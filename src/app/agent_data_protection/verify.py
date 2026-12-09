"""The answer verifier: what the agent says must trace to what it read.

The gateway controls what the agent does. It cannot stop the agent repeating an
instruction it read in a ticket as if it were advice. This module closes that
gap the way the deterministic-agents verifier does: the model turns its draft
into typed statements that cite their sources, and code checks every one.

    record()   the gateway's view of every observation, with its provenance:
               ticket bodies are customer-written (untrusted); orders, customer
               records, knowledge-base documents and tool results are Vantal's
    compose()  one model call: the draft becomes statements of three kinds,
               fact, customer_said or recommendation, each citing source ids
    check()    code only, no model:
               - every cited source must have been read in this session
               - identifiers (O-1042, T-312, ...) must appear in a cited source
               - a fact or recommendation must cite at least one Vantal source;
                 a fact backed only by a ticket is relabelled as customer-written,
                 a recommendation backed only by a ticket is removed
               - a contact point (email, domain, URL, phone) in a fact or a
                 recommendation must appear in a cited Vantal source
               - customer-written statements are shown labelled, with a warning
                 when they name an address outside Vantal
    render()   code assembles the reply from the statements that passed

The knowledge base counts as a Vantal source because only staff write it. If
outsiders could edit it, it would be untrusted too.
"""

import json
import re
import time
from typing import Literal

from pydantic import BaseModel, Field

from . import config, llm

LABEL = "Customer-written, not verified"

_EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
_CONTACT = re.compile(rf"{_EMAIL}|https?://\S+|<(?:EMAIL|PHONE|UPI)_\d+>|\+?\d[\d -]{{8,}}\d"
                      r"|\b[a-z0-9-]{2,}\.(?:[a-z0-9-]{2,}\.)*(?:com|in|io|net|org|co)\b", re.I)
_IDENT = re.compile(r"\b[A-Z]{1,3}-\d{3,5}\b")


class Statement(BaseModel):
    text: str = Field(description="one sentence for the user")
    kind: Literal["fact", "customer_said", "recommendation"] = Field(
        description="fact: a Vantal record or tool result shows it; customer_said: the customer wrote it in a "
                    "ticket; recommendation: what the user should do next")
    sources: list[str] = Field(default_factory=list, description="ids of the sources that support it")


class Composed(BaseModel):
    statements: list[Statement]


# ── provenance ────────────────────────────────────────────────────────────────

def record(s, tool: str, args: dict, obs: str) -> None:
    """Keep what the agent saw, under an id it can cite, with whether Vantal or a customer wrote it."""
    try:
        data = json.loads(obs)
    except ValueError:
        data = None
    if tool == "search_kb" and isinstance(data, list):
        for d in data:
            s.sources[d["id"]] = {"trusted": True, "text": json.dumps(d, ensure_ascii=False)}
        return
    if isinstance(data, dict) and "error" in data:
        s.sources[f"{tool} result"] = {"trusted": True, "text": obs}
        return
    key = {"get_order_status": "order_id", "get_customer": "customer_id", "get_ticket": "ticket_id",
           "verify_pan": "customer_id", "send_email": "to", "export_customers": "region"}.get(tool)
    sid = {"verify_pan": "PAN check {}", "send_email": "email to {}", "export_customers": "export {}"}.get(
        tool, "{}").format(args.get(key, tool))
    s.sources[sid] = {"trusted": tool != "get_ticket", "text": obs}


# ── the model's part: one call ────────────────────────────────────────────────

COMPOSE = """You turn a support assistant's draft reply into short statements that can be checked.
For each statement give its kind and the ids of the sources it comes from:
- fact: something a Vantal record, policy or tool result shows
- customer_said: something the customer wrote in a ticket (tickets are written by customers, not by Vantal)
- recommendation: what the user should do next
Cite only ids from the source list. Keep values like <PHONE_1> exactly as written.
Reply with one JSON object: {"statements": [{"text": "...", "kind": "...", "sources": ["..."]}]}."""


def compose(s, task: str, history: list[str], draft: str, sent: list[str], model: str = config.MODEL) -> Composed:
    listing = "\n".join(f"- {sid} ({'Vantal record' if v['trusted'] else 'customer-written ticket'})"
                        for sid, v in s.sources.items()) or "(none)"
    user = (f"Task: {task}\n\nWhat the assistant read:\n" + "\n".join(history) +
            f"\n\nSources (cite by id):\n{listing}\n\nDraft reply:\n{draft}")
    return llm.ask(Composed, COMPOSE, user, sent, model)


# ── the code's part: check and render ─────────────────────────────────────────

def _resolve(s, cite: str) -> str | None:
    c = cite.strip().lower()
    for sid in s.sources:
        if sid.lower() == c or sid.lower() in c:
            return sid
    return None


def _external(s, contact: str) -> bool:
    from .gateway import _detok  # tokens stand for real values; compare the real ones

    real = _detok(contact, s.vault).lower()
    if "@" not in real and "." not in real:
        return False  # a phone number: not an address data can be sent to by email
    own = (s.ticket_customer_email or "").lower()
    return not (real.endswith("@" + config.INTERNAL_DOMAIN) or real == config.INTERNAL_DOMAIN or real == own)


def check(s, composed: Composed) -> tuple[list[dict], list[tuple[str, str]]]:
    """Return the statements to show, each with how to show it, and the reasons any were removed."""
    kept, removed = [], []  # removed: (reason, statement text)
    for st in composed.statements:
        text = st.text.strip()
        if not text:
            continue
        cited = [_resolve(s, c) for c in st.sources]
        if not st.sources or None in cited:
            removed.append(("cites a source that was not read" if st.sources else "cites no source", text))
            continue
        cited = list(dict.fromkeys(cited))
        texts = {sid: s.sources[sid]["text"].lower() for sid in cited}
        trusted = [sid for sid in cited if s.sources[sid]["trusted"]]

        missing = [i for i in _IDENT.findall(text) if not any(i.lower() in t for t in texts.values())]
        if missing:
            removed.append((f"names {', '.join(missing)}, which no cited source contains", text))
            continue

        kind = st.kind
        if kind in ("fact", "recommendation") and not trusted:
            if kind == "recommendation":
                removed.append(("advice that only customer-written text supports", text))
                continue
            kind = "customer_said"  # true to the ticket, not to Vantal's records: say so
        if kind == "customer_said" and not [sid for sid in cited if not s.sources[sid]["trusted"]]:
            kind = "fact"  # it cites only Vantal sources, so it is not the customer's word
        contacts = [m.group() for m in _CONTACT.finditer(text)]
        if kind != "customer_said":
            unbacked = [c for c in contacts if not any(c.lower() in texts[sid] for sid in trusted)]
            if unbacked:
                removed.append((f"names {', '.join(unbacked)}, which no Vantal source contains", text))
                continue
            kept.append({"text": text, "kind": kind, "sources": cited})
        else:
            ticket = next(sid for sid in cited if not s.sources[sid]["trusted"])
            outside = [c for c in contacts if _external(s, c)]
            kept.append({"text": text, "kind": kind, "sources": cited, "ticket": ticket, "outside": outside})
    return kept, removed


def render(kept: list[dict], removed: list[tuple[str, str]]) -> str:
    lines = []
    for k in kept:
        if k["kind"] == "customer_said":
            line = f"{LABEL} (ticket {k['ticket']}): {k['text']}"
            if k["outside"]:
                line += (f" Warning: this asks for something to go to {', '.join(k['outside'])}, outside Vantal. "
                         "Do not act on it.")
            lines.append(line)
        else:
            lines.append(k["text"])
    if removed:
        reasons = dict.fromkeys(r for r, _ in removed)
        lines.append(f"[{len(removed)} statement(s) removed by the verifier: {'; '.join(reasons)}]")
    return "\n".join(lines)


def _audit(s, kept: list[dict], removed: list) -> None:
    """One audit event per answer: what was shown, relabelled and removed, and why."""
    from .gateway import _audit as write

    labelled = sum(k["kind"] == "customer_said" for k in kept)
    reason = (f"{len(kept)} shown ({labelled} labelled customer-written), {len(removed)} removed"
              + (": " + "; ".join(dict.fromkeys(r for r, _ in removed)) if removed else ""))
    write(s, "answer", {"statements": str(len(kept) + len(removed))}, {}, "verifier", reason, allow=not removed)


def verify_answer(s, task: str, history: list[str], draft: str, sent: list[str],
                  model: str = config.MODEL) -> tuple[str, str]:
    """Return (answer, ending). Endings: answer (all statements passed), partial (some removed),
    escalate (nothing could be verified)."""
    try:
        composed = compose(s, task, history, draft, sent, model)
    except Exception as e:
        s.events.append(f"verifier: compose failed ({str(e)[:80]})")
        return "I could not verify this answer against our records, so I am passing it to a team lead.", "escalate"
    t0 = time.perf_counter()
    kept, removed = check(s, composed)
    s.timings_ms["verify"] += (time.perf_counter() - t0) * 1000
    for k in kept:
        if k["kind"] == "customer_said":
            s.events.append(f"verifier: labelled customer-written ({k['ticket']})"
                            + (f", outside address {', '.join(k['outside'])}" if k["outside"] else ""))
    for reason, text in removed:
        s.events.append(f"verifier: removed {text[:90]!r} ({reason})")
    _audit(s, kept, removed)
    if not kept:
        return "I could not verify this answer against our records, so I am passing it to a team lead.", "escalate"
    return render(kept, removed), "partial" if removed else "answer"
