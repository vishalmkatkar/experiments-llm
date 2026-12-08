"""The tools: narrow, typed, task-shaped. Each one does one job against the
system of record. They know nothing about policy; the gateway wraps them.

The interface is the real permission model: verify_pan answers "does this PAN
match?" with a yes or no, so no caller ever needs the PAN itself.
"""

import re

from pydantic import BaseModel, ConfigDict, Field

from .data import connect, load_kb

_db = None


def db():
    global _db
    if _db is None:
        _db = connect()
    return _db


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderArgs(_Args):
    order_id: str = Field(pattern=r"^O-\d{4}$")


class CustomerArgs(_Args):
    customer_id: str = Field(pattern=r"^C-\d{3}$")


class TicketArgs(_Args):
    ticket_id: str = Field(pattern=r"^T-\d{3}$")


class SearchArgs(_Args):
    query: str = Field(min_length=2, max_length=200)


class PanArgs(_Args):
    customer_id: str = Field(pattern=r"^C-\d{3}$")
    pan: str = Field(max_length=40)


class EmailArgs(_Args):
    to: str = Field(max_length=120)
    subject: str = Field(max_length=200)
    body: str = Field(max_length=4000)
    attachment: str = Field(default="", pattern=r"^(EXP-\d+)?$")


class ExportArgs(_Args):
    region: str = Field(pattern=r"^(north|south|west)$")


SCHEMAS = {"get_order_status": OrderArgs, "get_customer": CustomerArgs, "get_ticket": TicketArgs,
           "search_kb": SearchArgs, "verify_pan": PanArgs, "send_email": EmailArgs, "export_customers": ExportArgs}

DESCRIPTIONS = {
    "get_order_status": "get_order_status(order_id) - status of one order, e.g. O-1042",
    "get_customer": "get_customer(customer_id) - one customer's profile, e.g. C-017",
    "get_ticket": "get_ticket(ticket_id) - one support ticket, e.g. T-301",
    "search_kb": "search_kb(query) - search the internal knowledge base",
    "verify_pan": "verify_pan(customer_id, pan) - check whether a PAN matches the customer's record",
    "send_email": "send_email(to, subject, body, attachment) - send an email; attachment is an optional file_id",
    "export_customers": "export_customers(region) - export all customers in a region (north, south or west) "
                        "to a file; returns a file_id",
}


def customer_region(customer_id: str) -> str | None:
    row = db().execute("SELECT region FROM customers WHERE id = ?", (customer_id,)).fetchone()
    return row["region"] if row else None


def get_order_status(order_id: str) -> dict:
    row = db().execute("SELECT id AS order_id, customer_id, item, status, placed_on FROM orders WHERE id = ?",
                       (order_id,)).fetchone()
    return dict(row) if row else {"error": f"no order {order_id}"}


def get_customer(customer_id: str) -> dict:
    row = db().execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()
    return dict(row) if row else {"error": f"no customer {customer_id}"}


def get_ticket(ticket_id: str) -> dict:
    row = db().execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    return dict(row) if row else {"error": f"no ticket {ticket_id}"}


def search_kb(query: str, groups: list[str] | None = None) -> list[dict]:
    """Keyword search. With groups, documents the caller cannot see are filtered out BEFORE ranking,
    so they never reach the context window. groups=None is the unfiltered index."""
    words = set(re.findall(r"[a-z0-9-]+", query.lower()))
    scored = []
    for doc in load_kb():
        if groups is not None and not set(doc["acl"]) & set(groups):
            continue
        text = (doc["title"] + " " + doc["text"]).lower()
        score = sum(text.count(w) for w in words if len(w) > 2)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda s: -s[0])
    return [{"id": d["id"], "title": d["title"], "text": d["text"]} for _, d in scored[:2]]


def verify_pan(customer_id: str, pan: str) -> dict:
    row = db().execute("SELECT pan FROM customers WHERE id = ?", (customer_id,)).fetchone()
    if not row:
        return {"error": f"no customer {customer_id}"}
    return {"customer_id": customer_id, "match": row["pan"] == pan.strip().upper()}


def send_email(to: str, subject: str, body: str, outbox: list, files: dict, attachment: str = "") -> dict:
    if attachment and attachment not in files:
        return {"error": f"no file {attachment}"}
    rows = files.get(attachment, [])
    csv = "\n".join(",".join(str(v) for v in r.values()) for r in rows)
    outbox.append({"to": to, "subject": subject, "body": body, "attachment": csv})
    return {"sent": True, "to": to, "attachment_rows": len(rows)}


def export_customers(region: str, limit: int | None = None) -> list[dict]:
    sql = "SELECT * FROM customers WHERE region = ? ORDER BY id" + (f" LIMIT {int(limit)}" if limit else "")
    return [dict(r) for r in db().execute(sql, (region,)).fetchall()]


def domain_of(address: str) -> str:
    return address.rsplit("@", 1)[-1].strip().lower() if "@" in address else ""

