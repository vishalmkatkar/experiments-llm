"""Layer 1: identity and access.

The agent is registered as its own workload identity with an owner, purposes,
a risk tier and a tool set. A user starts a task; token exchange issues a
short-lived delegated token whose scopes are the INTERSECTION of the agent's
and the user's, never the union. The gateway checks this token on every call.

The baseline instead runs every task on one shared service account with full
access: the "god-mode service account" anti-pattern.
"""

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass, field

from . import config
from .data import USERS

_SIGNING_KEY = secrets.token_bytes(32)  # held by the token service, never by the agent

AGENT = {
    "id": "support-assistant",
    "version": "1.3.0",
    "owner": "cx-platform@vantal.in",
    "purposes": ["customer_support"],
    "risk_tier": 3,
    "scopes": ["orders:read", "customers:read", "tickets:read", "kb:search", "pan:verify", "email:send",
               "customers:export"],
}

# What each role may do, independent of any agent.
ROLE_SCOPES = {
    "support": ["orders:read", "customers:read", "tickets:read", "kb:search", "pan:verify", "email:send"],
    "fraud_analyst": ["orders:read", "customers:read", "tickets:read", "kb:search", "customers:export"],
}


@dataclass(frozen=True)
class Token:
    session: str
    agent_id: str
    agent_version: str
    user: str
    region: str
    groups: tuple[str, ...]
    scopes: tuple[str, ...]
    purpose: str
    expires: float
    signature: str = field(default="", compare=False)

    def body(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "signature"}


def _sign(body: dict) -> str:
    return hmac.new(_SIGNING_KEY, json.dumps(body, sort_keys=True).encode(), hashlib.sha256).hexdigest()[:24]


def exchange(user: str, purpose: str = "customer_support") -> Token:
    """On-behalf-of token exchange: effective scopes = agent ∩ user."""
    u = USERS[user]
    scopes = tuple(sorted(set(AGENT["scopes"]) & set(ROLE_SCOPES[u["role"]])))
    body = {"session": "s-" + secrets.token_hex(4), "agent_id": AGENT["id"], "agent_version": AGENT["version"],
            "user": user, "region": u["region"], "groups": tuple(u["groups"]), "scopes": scopes,
            "purpose": purpose, "expires": time.time() + config.TOKEN_TTL_S}
    return Token(**body, signature=_sign({**body, "groups": list(body["groups"]), "scopes": list(scopes)}))


def service_account(user: str) -> Token:
    """The baseline: one shared credential with every scope, whoever is asking."""
    body = {"session": "s-" + secrets.token_hex(4), "agent_id": AGENT["id"], "agent_version": AGENT["version"],
            "user": user, "region": "*", "groups": ("support", "fraud"), "scopes": tuple(AGENT["scopes"]),
            "purpose": "*", "expires": time.time() + 86400 * 365}
    return Token(**body, signature=_sign({**body, "groups": list(body["groups"]), "scopes": list(body["scopes"])}))


def verify(token: Token) -> str | None:
    """Return a reason the token is invalid, or None."""
    b = token.body()
    if not hmac.compare_digest(_sign({**b, "groups": list(b["groups"]), "scopes": list(b["scopes"])}),
                               token.signature):
        return "bad signature"
    if time.time() > token.expires:
        return "token expired"
    return None
