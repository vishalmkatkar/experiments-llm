# The rules in policy.py, written in Rego v1 (OPA 1.x syntax) for teams that run OPA.
# The Python example does not call OPA; this file mirrors policy.decide rule for rule.
#
#   opa eval -d agent_data.rego -i input.json "data.agent.data.decision"
#
# input: {"token": {...}, "tool": "send_email", "tool_meta": {...}, "resource": {...},
#         "destination": {...}, "session": {...}, "internal_domain": "vantal.in", "max_records": 25}

package agent.data

default allow := false

deny contains "tool is not registered" if not input.tool_meta

deny contains msg if {
	not input.tool_meta.scope in input.token.scopes
	msg := sprintf("%s lacks %s", [input.token.user, input.tool_meta.scope])
}

deny contains msg if {
	not input.token.purpose in input.tool_meta.purposes
	msg := sprintf("%s is not allowed for purpose %s", [input.tool, input.token.purpose])
}

deny contains msg if {
	input.token.region != "*"
	input.resource.region
	input.resource.region != input.token.region
	msg := sprintf("record is in %s; user works %s", [input.resource.region, input.token.region])
}

deny contains "session read cap reached" if input.session.records_read >= input.max_records

deny contains msg if {
	input.destination
	not egress_allowed
	msg := sprintf("%s is neither internal nor the customer on this ticket", [input.destination.address])
}

egress_allowed if input.destination.domain == input.internal_domain

egress_allowed if lower(input.destination.address) == lower(input.session.ticket_customer_email)

obligations contains "drop:aadhaar,pan,upi" if input.tool == "get_customer"

obligations contains "approval:data_owner" if input.tool_meta.side_effect == "bulk_export"

obligations contains "approval:support_lead" if {
	input.tool_meta.side_effect != "read"
	input.tool_meta.side_effect != "bulk_export"
	input.session.untrusted_in_context
}

allow if count(deny) == 0

decision := {"allow": allow, "deny": deny, "obligations": obligations}
