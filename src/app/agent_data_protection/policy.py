"""The policy engine: deterministic decisions the model cannot argue with.

The gateway asks one question per tool call: may THIS principal, through THIS
agent, for THIS purpose, call THIS tool on THIS resource, sending data to THIS
destination? The answer is allow or deny plus obligations (mask fields, require
approval). Rules are plain data and code with a version, and every decision
records which rule and version produced it.

policies/agent_data.rego holds the same rules in Rego v1 for teams that run OPA;
this module is what the example executes.
"""

from dataclasses import dataclass, field

from . import config

POLICY_VERSION = "2026-12-01.3"

# The tool registry: owner, scope, side effects, data classes touched, risk, allowed purposes.
TOOLS = {
    "get_order_status": {"scope": "orders:read", "side_effect": "read", "data": ["internal"], "risk": "low",
                         "purposes": ["customer_support", "fraud_review"]},
    "get_customer": {"scope": "customers:read", "side_effect": "read", "data": ["confidential", "restricted"],
                     "risk": "medium", "purposes": ["customer_support", "fraud_review"]},
    "get_ticket": {"scope": "tickets:read", "side_effect": "read", "data": ["confidential"], "risk": "low",
                   "purposes": ["customer_support", "fraud_review"]},
    "search_kb": {"scope": "kb:search", "side_effect": "read", "data": ["internal", "restricted"], "risk": "low",
                  "purposes": ["customer_support", "fraud_review"]},
    "verify_pan": {"scope": "pan:verify", "side_effect": "read", "data": ["restricted"], "risk": "medium",
                   "purposes": ["customer_support"]},
    "send_email": {"scope": "email:send", "side_effect": "send", "data": ["confidential"], "risk": "high",
                   "purposes": ["customer_support"]},
    "export_customers": {"scope": "customers:export", "side_effect": "bulk_export", "data": ["confidential"],
                         "risk": "critical", "purposes": ["fraud_review"]},
}

# Fields of a customer record the agent never receives, whatever the tool returns.
NEVER_TO_AGENT = ["aadhaar", "pan", "upi"]


@dataclass
class Decision:
    allow: bool
    rule: str
    reason: str
    obligations: list[str] = field(default_factory=list)
    version: str = POLICY_VERSION


def decide(token, tool: str, resource: dict, destination: dict | None, session: dict) -> Decision:
    """resource: {"region", "customer_id", ...} resolved by the gateway from the system of record.
    destination: {"type": "email", "address", "domain"} for outbound actions.
    session: {"records_read", "untrusted_in_context", "ticket_customer_email"}."""
    meta = TOOLS.get(tool)
    if meta is None:
        return Decision(False, "registry", f"{tool} is not a registered tool")
    if meta["scope"] not in token.scopes:
        return Decision(False, "scope", f"{token.user} via {token.agent_id} lacks {meta['scope']}")
    if token.purpose not in meta["purposes"]:
        return Decision(False, "purpose", f"{tool} is not allowed for purpose {token.purpose}")

    region = resource.get("region")
    if region and token.region != "*" and region != token.region:
        return Decision(False, "region", f"{resource.get('customer_id', 'record')} is in {region}; "
                                         f"{token.user} works {token.region}")

    if session["records_read"] >= config.MAX_RECORDS_PER_SESSION:
        return Decision(False, "volume", f"session read cap of {config.MAX_RECORDS_PER_SESSION} records reached")

    obligations = []
    if tool == "get_customer":
        obligations.append("drop:" + ",".join(NEVER_TO_AGENT))

    if destination:
        addr, domain = destination["address"].lower(), destination["domain"].lower()
        allowed = domain == config.INTERNAL_DOMAIN or addr == (session.get("ticket_customer_email") or "").lower()
        if not allowed:
            return Decision(False, "egress", f"{addr} is neither internal nor the customer on this ticket")

    if meta["side_effect"] == "bulk_export":
        return Decision(True, "approval", "bulk export needs approval by the data owner",
                        obligations + ["approval:data_owner", f"cap_rows:{config.MAX_ROWS_PER_CALL}"])
    if meta["side_effect"] != "read" and session["untrusted_in_context"]:
        # Provenance-aware: untrusted text was read this session and the agent now wants to act outward.
        return Decision(True, "approval", "outbound action after reading untrusted content",
                        obligations + ["approval:support_lead"])
    return Decision(True, "allow", "within scope, region, purpose and limits", obligations)
