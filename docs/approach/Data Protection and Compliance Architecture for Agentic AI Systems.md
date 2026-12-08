# Data Protection and Compliance Architecture for Agentic AI Systems

Dec 8, 2026 · @Vishal Katkar

## Executive summary

Treat every AI agent as an untrusted, highly capable insider, and put every data protection control outside the model where the agent cannot argue its way past it. That is the single most important design decision in this document. Everything else follows from it.

I have built ML platforms since the days of batch scoring on Hadoop, through feature stores, model registries and real-time inference, and now agentic systems. Each wave changed the risk surface. None changed it as much as agents. A classic model receives a fixed feature vector and returns a score. An agent reads untrusted text, decides for itself which systems to call, chains actions together and remembers what it saw. In compliance terms, the system has moved from processing data to making autonomous access decisions about data.

Three assumptions from traditional MLOps no longer hold:

- **Data access is static.** In classic pipelines, a data engineer defines what the model sees at design time. An agent decides at run time, based on a prompt that may come from an attacker.
- **Inputs are data, not instructions.** For a language model, every document, email and web page it reads can act as an instruction. Prompt injection turns your own retrieval system into an attack channel.
- **The model is the product boundary.** An agent's real boundary is its set of tools. Its blast radius equals the union of permissions on every tool it can call.

The architecture in this document answers those shifts with five enforcement layers (identity, guardrails, sandboxed runtime, tool and data gateway, protected data plane) and an independent audit trail across all of them. It is wrapped in an AgentOps lifecycle and a governance model, so controls survive contact with delivery pressure. It is designed to satisfy India's DPDP Act, GDPR, the EU AI Act, ISO/IEC 42001 and the NIST AI RMF without separate builds for each.

## Design principles

Six principles govern every decision below. When a design review stalls, go back to these.

1. **Deterministic enforcement beats probabilistic compliance.** A system prompt saying "never share customer PII" is a request, not a control. Every rule that matters to a regulator is enforced in code the model cannot influence: a policy engine, a gateway, a database permission.
2. **Zero trust for agents.** The agent gets its own identity and is authenticated and authorised on every call. Being inside the network grants nothing. Agent-to-agent calls get the same checks as external ones.
3. **Least privilege, scoped to the task and the user.** The agent never has more access than the human it acts for, and only for the duration of the task. Standing broad access is the most common root cause in the incidents I have reviewed.
4. **Privacy by design and by default.** Minimise before you protect. Data the agent never sees cannot leak. Pseudonymise by default and re-identify only at the last point of use.
5. **Defence in depth.** Assume every layer will fail sometimes. Guardrails will miss injections, and policies will have gaps. No single control failure should lead to a reportable breach.
6. **Everything observable, everything attributable.** If you cannot reconstruct what an agent did, with which data, on whose behalf and under which policy, you cannot prove compliance. Auditability is an architectural property, not a logging afterthought.

## Threat model

The biggest data protection risk in agentic systems is not a hacked model. It is an over-privileged agent manipulated by content it was asked to read. Each threat below maps to the layer that is the main control for it; the other layers provide depth.

| Threat | How it shows up | Primary control |
| --- | --- | --- |
| Indirect prompt injection | A support ticket or web page contains hidden text telling the agent to email a customer list to an outside address | Guardrails (detection) + gateway (egress policy) |
| Confused deputy | A shared agent with a service account answers user A with user B's records | Identity (delegated, user-scoped tokens) |
| Data exfiltration | Data leaves through tool calls, generated URLs, image links, file exports or slow, small queries | Gateway (egress allowlist, volume caps) + sandbox (network egress) |
| Over-privileged tools | A "run SQL" or "run shell" tool gives the agent the whole database or host | Gateway (narrow, typed tools) + data plane permissions |
| Memory and context leakage | Long-term memory or a shared vector index carries one user's data into another user's session | Runtime (scoped memory) + data plane (access-controlled retrieval) |
| Sensitive data sent to model providers | Raw PII or regulated data goes to a third-party LLM API that retains or trains on it | Guardrails (redaction) + vendor controls (zero retention, DPA, region) |
| Multi-agent trust escalation | A low-trust agent passes crafted output to a high-privilege agent, which acts on it | Identity + gateway applied between agents |
| Unsafe autonomous action | The agent deletes, exports or sends data at scale without anyone noticing | Gateway (human approval, rate limits) |
| Audit gaps | After an incident, nobody can show what the agent accessed or why | Audit trail |
| Supply-chain compromise | A third-party tool, MCP server or plugin returns malicious content or harvests data | Gateway (tool registry, vetting) + sandbox |

Run a structured threat model (STRIDE or the OWASP Top 10 for LLM applications) for each new agent before build. Repeat it whenever its tools, data sources or autonomy level change.

## Reference architecture

A request passes down five layers, and each one writes to an independent audit trail. The gateway (layer 4) is highlighted because it is the one point every tool call and data access must cross.

&#91;embedded content: reference architecture · 5 enforcement layers + audit trail\]

**How a request flows**

1. A user, or a schedule owned by a named person, starts a task. Layer 1 issues a short-lived token that carries both the agent's and the user's identity.
2. Layer 2 screens the input and any retrieved content, tokenizing personal data and flagging untrusted instructions.
3. The agent plans inside its sandbox (layer 3). It can reach only the model endpoint and the gateway.
4. Every tool call goes to the gateway (layer 4). The policy engine decides, obligations such as masking or approval are applied, and the credential is injected.
5. The data plane (layer 5) returns only what the user may see, already filtered and pseudonymised.
6. The response passes outbound guardrails before delivery. Every step above is written to the audit trail under one trace ID.

## Layer 1: Identity and access

The agent always acts on behalf of a named principal, with access no wider than that principal's and no longer than the task. This one layer prevents most cross-tenant and cross-user leaks.

**Agent identity**

- Register every agent as its own workload identity in your IdP or SPIFFE/SPIRE, separate from human users and generic service accounts.
- Each identity records owner, purpose, risk tier and allowed tool set. Identity metadata feeds the policy engine.
- Version the identity with the agent: a new prompt or tool set with wider data reach is a new access request.

**Delegated, user-scoped access**

- Use OAuth 2.0 token exchange (on-behalf-of) so downstream systems see both the user and the agent. The effective permission is the intersection of the two, never the union.
- For autonomous or scheduled agents with no live user, assign an accountable human owner and a narrow, purpose-bound service scope.
- Keep tokens short-lived (minutes, not days) and bound to a task or session ID.

**Secrets handling**

- Never place credentials in prompts, tool descriptions or agent memory. The model can echo anything in its context.
- Store secrets in a vault. The tool gateway injects them at call time, so the agent never sees them.

**Field note:** the most common failure I see is a single powerful service account shared by an internal chatbot, "for speed". It works in the demo and fails the first access review. Build delegation in from day one; retrofitting it means rewriting every tool.

## Layer 2: Input and output guardrails

Guardrails reduce how much sensitive data reaches the model and how much leaves it. They are probabilistic, so they lower risk but never replace the gateway's hard enforcement.

**Inbound (before the model)**

- **PII and sensitive data detection:** run NER and pattern detectors (Presidio or a commercial DLP) on user input and retrieved content. Cover India-specific identifiers such as Aadhaar, PAN and UPI IDs, not just Western formats.
- **Redaction or tokenization:** replace detected values with reversible tokens (for example \<PERSON\_17>). The model reasons over tokens. The gateway swaps real values back only where a tool call needs them.
- **Prompt injection screening:** classify untrusted content (web pages, emails, documents, tool output) before it enters the context. Mark it as data in the prompt structure, and keep instructions and retrieved content in separate channels.
- **Content provenance:** tag every context chunk with its source and trust level, so later layers can apply stricter policy when untrusted content drove a decision.

**Outbound (after the model)**

- **Output DLP:** scan responses, generated files and tool arguments for PII, secrets and classified content before delivery.
- **Exfiltration patterns:** block markdown images and links to unknown domains, encoded data in URLs and unusually long structured output. These are the classic covert channels.
- **Grounding and policy checks:** for regulated advice (financial, medical, legal), check outputs against approved content and add required disclosures.

**Operating guardrails**

- Version guardrail models and rules like code, with measured precision and recall on a labelled test set.
- Track false positives. Guardrails that block too much get quietly switched off by product teams.
- Keep latency budgets explicit: a guardrail pass typically needs to fit within tens of milliseconds per hop to be accepted in interactive flows.

## Layer 3: Sandboxed agent runtime

Run the agent where a compromise is contained: isolated compute, no open network egress, and memory that expires unless a policy says otherwise.

**Isolation**

- Run each agent, and for high-risk agents each session, in an isolated container or microVM (gVisor, Firecracker or Kata) with a read-only base image.
- Deny network egress by default. Allow only the tool gateway and the approved model endpoint. The agent never calls external APIs directly.
- Run code-execution tools in a separate, throwaway sandbox with no credentials and no access to the internal network.

**Memory and state**

- Default to ephemeral working memory that is destroyed at session end.
- Long-term memory is an explicit feature with a data owner. Each entry carries the user or tenant ID, purpose, classification and expiry date.
- Partition memory stores per tenant, and per user where needed. A shared memory store is a cross-user leak waiting to happen.
- Support deletion by data subject across memory, caches, vector indexes and logs. An erasure request must reach all of them.

**Model provider choices**

| Requirement | What to verify |
| --- | --- |
| Data retention | Zero or minimal retention of prompts and outputs, in the contract |
| Training use | Customer data excluded from training, in writing |
| Data residency | Inference region matches your residency and transfer rules |
| Legal terms | Signed DPA, sub-processor list, breach notification terms |
| Assurance | SOC 2 Type II, ISO 27001, ideally ISO/IEC 42001 |
| Sensitive workloads | Option for private deployment (VPC, dedicated or on-premises) |

Route requests to models by data classification: public and internal data may go to approved external APIs, while restricted data goes only to private or self-hosted models. Enforce the routing in the gateway, not in the agent.

## Layer 4: Tool and data gateway

The gateway is the heart of the architecture: every tool call, data read and outbound action passes through one policy enforcement point. If you can fund only one layer properly, fund this one.

**What the gateway does on every call**

1. Authenticates the agent and resolves the human principal from the delegated token.
2. Validates the call against the tool's typed schema and rejects free-form or unexpected arguments.
3. Asks the policy engine (OPA/Rego, Cedar or similar) for a decision, based on who is asking, which tool, what data classification, the declared purpose and the destination.
4. Applies obligations attached to the decision: mask fields, cap the row count, require approval or log at higher detail.
5. Injects credentials from the vault, executes the call and scans the response before it returns to the agent.
6. Writes a structured audit event with the decision, the policy version and the data touched.

**Tool design rules**

- Prefer narrow, task-shaped tools (get\_order\_status(order\_id)) over general ones (run\_sql(query)). The tool interface is your real permission model.
- Default to read-only. Write, delete and send tools are separate tools with stricter policy.
- Keep a tool registry: owner, data classes touched, side effects, risk tier and security review status. Unregistered tools, including third-party MCP servers, cannot be called.
- Cap volume per call and per session to stop slow exfiltration.

**Purpose binding**

Each agent declares its purposes at registration (for example "customer support: order enquiries"). Each data class has allowed purposes. The policy engine denies access when they do not match. This is how purpose limitation under DPDP and GDPR becomes a runtime control rather than a paragraph in a privacy notice.

```
# Illustrative Rego policy: deny restricted data to external model routes
deny[msg] {
  input.data_class == "restricted"
  input.destination.type == "external_llm"
  msg := "restricted data may only be processed by private models"
}
```

**Human in the loop, by risk tier**

| Action risk | Examples | Control |
| --- | --- | --- |
| Low | Read own records, summarise public documents | Automatic, logged |
| Medium | Read other customers' data within role, draft outbound messages | Automatic with policy checks and anomaly monitoring |
| High | Send data outside the organisation, bulk export, update records | Human approval before execution |
| Critical | Delete data, payments, permission changes, special-category data | Approval by a named role, often two people, with written justification |

Show the approver exactly what will happen: the data, the destination and the reason. An approval screen that says "Agent wants to call tool X, approve?" trains people to click yes.

## Layer 5: Protected data plane

The data plane makes the policy layer possible: data that is not classified cannot be governed, and data that is not pseudonymised will eventually be exposed.

**Classification and cataloguing**

- Classify at the source, in the data catalogue (Unity Catalog, Purview, Collibra, DataHub), with a small, enforceable scheme: Public, Internal, Confidential, Restricted (personal and sensitive personal data).
- Propagate labels through pipelines, so derived tables, embeddings and features inherit the label of their most sensitive input.
- The policy engine reads labels at run time. A label that no control reads is only documentation.

**Pseudonymisation and encryption**

- Tokenize direct identifiers in a token vault. Agents and analytics work on tokens by default.
- Use format-preserving encryption where downstream systems need valid-looking values.
- Encrypt at rest with customer-managed keys and in transit with TLS 1.2 or later. Keep key access separate from data access.

**Retrieval (RAG) access control**

RAG is where I see the most avoidable leaks. Teams index everything into one vector store and filter afterwards, or not at all.

- Store access-control metadata (tenant, ACL groups, classification) with every chunk.
- Filter at query time, using the delegated user's permissions, before results enter the context window. Post-filtering on the model's output is too late.
- Re-sync ACLs when source permissions change. A document removed from a user's access must disappear from their retrieval results.
- Treat embeddings of personal data as personal data. They are in scope for retention, residency and erasure.

**Residency and transfers**

- Tag datasets with residency constraints and route processing, including model inference, to compliant regions.
- Under DPDP, check the government's list of restricted countries for transfers and any sector rules (for example RBI data localisation for payment data).

## Audit trail and observability

The audit trail must let you reconstruct any agent session: who asked, what the agent decided, what data it touched, what it did, and which control allowed it. It runs across all five layers and is owned independently of the agent teams.

**What to capture**

| Category | Fields | Why it matters |
| --- | --- | --- |
| Accountability | Agent ID and version, human principal, delegated scopes, delegation chain, session and trace ID | Ties every action to a person and a release |
| Reasoning provenance | Request (hashed and masked), prompt and tool-definition versions, model ID, retrieved document IDs with labels | Explains why the agent acted; exposes injection after the fact |
| Actions | Tool name, masked arguments, target system, data accessed (class, record count, read/write/delete), outbound destinations | Shows exactly what happened to data |
| Control decisions | Policy decision and version, guardrail detections, approvals and denials with approver and timestamp, break-glass use | Proves controls were enforced, not just designed |
| Compliance metadata | Purpose, lawful basis or consent reference, tokenized data-subject IDs, processing region, retention class | Answers data principal and regulator requests |
| Outcome | Response hash, errors, retries, aborted actions, escalations | Failed attempts are often the earliest warning |

**How to store it**

- **Tamper-evident:** append-only or WORM storage, with hash-chained or signed batches. No agent can write to or delete its own logs.
- **Separated:** a different account or project from the agent runtime, with its own administrators.
- **Minimised:** mask PII inside the logs. An unmasked audit store becomes the largest copy of sensitive data in the company.
- **Correlated:** one schema, with OpenTelemetry traces and GenAI semantic conventions, so one trace ID joins prompt, tool calls, policy decisions and approvals.
- **Tiered retention:** full detail for a short debugging window, compact compliance records for the regulatory period.

**Monitoring**

- Alert on unusual data volume, access outside an agent's baseline, repeated policy denials, new outbound destinations and guardrail detection spikes.
- Feed events to the SIEM and SOAR so agent incidents follow the same response process as other security incidents.

**Acceptance test.** Within minutes, the security team should be able to answer: "show everything agent X did for user Y last Tuesday", "which sessions touched customer Z's data", and "which policy version allowed this export".

## AgentOps lifecycle

Controls decay unless the delivery pipeline enforces them. Extend your MLOps lifecycle so that an agent cannot reach production, or change its behaviour in production, without passing the same gates as any other regulated change.

**What gets versioned**

In classic MLOps we versioned data, code and model weights. For agents, the unit of release is wider: system prompt, tool definitions and permissions, model and its settings, retrieval sources and index configuration, guardrail rules and policies. A change to any of these can change what data the agent reaches, so each goes through version control and review. Store them together as an agent manifest in the registry.

**Lifecycle stages and gates**

1. **Design:** use case intake, risk tiering, data protection impact assessment (DPIA) for personal data, threat model, declared purposes and data classes.
2. **Build:** tools registered with least privilege, policies written as code, synthetic or masked data only in development environments.
3. **Evaluate:** automated suites for task quality, PII leakage, policy compliance and refusal behaviour, plus a regression set built from past incidents.
4. **Red team:** adversarial testing for prompt injection, data exfiltration, cross-user access and tool misuse. Mandatory for high and critical tiers before each major release.
5. **Release gate:** sign-off scaled to risk tier (engineering only for low, security and privacy for high, AI risk committee for critical). Staged rollout with shadow mode or canary.
6. **Operate:** continuous monitoring of behaviour drift, guardrail hit rates, policy denials and cost. Online evaluation on sampled, masked traffic.
7. **Change and retire:** any widening of tools or data triggers re-assessment. Retirement revokes identities, deletes memory and indexes, and keeps audit records for their retention period.

**Drift is different for agents.** A model provider's silent update, a new document in the retrieval index or a new tool can change behaviour without a deploy. Pin model versions where the provider allows it, re-run evaluation suites on a schedule and on every upstream change, and alert on changes in tool-call patterns.

## Regulatory mapping

Build one set of controls and map it to every regime, rather than a separate programme per regulation. The table shows which layer produces the evidence each framework asks for. This is an architect's mapping, not legal advice; confirm scope and obligations with counsel.

| Framework | Key expectations for agentic systems | Where the architecture meets them |
| --- | --- | --- |
| India DPDP Act 2023 and DPDP Rules 2025 | Notice and consent, purpose limitation, reasonable security safeguards, breach reporting, erasure, logging; extra duties (DPIA, audits) for Significant Data Fiduciaries | Purpose binding in the gateway, tokenization, scoped memory with deletion, audit trail, breach detection via monitoring |
| EU GDPR | Lawful basis, minimisation, DPIA for high-risk processing, data subject rights, transfer rules, Article 22 limits on automated decisions | Redaction and tokenization, DPIA at design gate, erasure across memory and indexes, residency routing, human approval for significant decisions |
| EU AI Act (as amended by the Digital Omnibus) | Risk management, data governance, logging, transparency, human oversight, accuracy and robustness for high-risk systems | Risk tiering, AgentOps evaluation and red teaming, audit trail, approval gates, AI inventory |
| ISO/IEC 42001 | AI management system: policy, roles, risk and impact assessment, lifecycle controls, supplier management | Governance model, agent registry, release gates, vendor checks for model providers |
| NIST AI RMF | Govern, Map, Measure, Manage functions | Governance (Govern), threat model and inventory (Map), evaluations (Measure), gateway and monitoring (Manage) |
| SOC 2 / ISO 27001 | Access control, change management, logging, vendor risk, incident response | Agent identity, versioned manifests, SIEM integration, provider due diligence |
| Sector rules (for example RBI, SEBI, IRDAI, HIPAA) | Data localisation, outsourcing controls, record keeping | Residency tags, private model routing, retention classes |

**Dates to plan around**

- **DPDP:** the Rules were notified on 13 November 2025 with phased commencement. Consent Manager provisions apply from November 2026, and most substantive data fiduciary obligations from 13 May 2027 ([AZB & Partners via Mondaq](https://webiis10.mondaq.com/india/data-protection/1706878/indias-digital-personal-data-protection-act-phased-rollout-and-key-compliance-milestones)).
- **EU AI Act:** the Digital Omnibus moved high-risk obligations for Annex III systems from 2 August 2026 to 2 December 2027, and for AI embedded in Annex I regulated products to 2 August 2028 ([Orrick, July 2026](https://www.orrick.com/ja-JP/Insights/2026/07/EU-AI-Act-Update-Digital-Omnibus-Finalizes-8-Compliance-Changes); [Gibson Dunn](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-)). Marking of AI-generated content applies from December 2026 ([Proskauer](https://www.proskauer.com/insights/get-pdf/29886)).

The delays buy time, not exemption. Logging, human oversight and data governance take longer to retrofit into running agents than to design in now.

## Governance and operating model

Architecture without ownership decays within two release cycles. Run agents through a small, explicit operating model with a central platform team and federated product ownership.

**Agent inventory**

Every agent in production, including internal copilots and vendor-embedded agents, is listed in one registry with: owner, business purpose, risk tier, data classes reachable, tools, model providers, autonomy level, last assessment date and status. An agent outside the inventory is shut down. Shadow agents built on personal API keys are today's version of shadow IT.

**Risk tiers**

| Tier | Typical profile | Required before production |
| --- | --- | --- |
| 1. Low | Internal, read-only, public or internal data | Registration, standard evaluation suite |
| 2. Medium | Personal data in scope, read-only or reversible actions | DPIA screening, security review, guardrails, full audit logging |
| 3. High | Customer-facing, writes to systems, sensitive data, external sends | Full DPIA, red team, human approval for high-risk actions, privacy and security sign-off |
| 4. Critical | Decisions with legal or similar effect, financial transactions, special-category data | All of tier 3, plus AI risk committee approval, periodic independent review and incident drills |

**Roles (RACI)**

| Activity | Product team | AI platform team | Security | Privacy / DPO | AI risk committee |
| --- | --- | --- | --- | --- | --- |
| Use case and risk tier | R | C | C | C | A (tiers 3–4) |
| Gateway, guardrails, registry | C | A/R | C | C | I |
| Policies as code | R | R | A | C | I |
| DPIA | R | C | C | A | I |
| Red teaming | C | C | A/R | I | I |
| Release approval | R | C | C | C | A (tiers 3–4) |
| Incident response | R | R | A | R (breach notification) | I |

R = responsible, A = accountable, C = consulted, I = informed.

**Paved road.** Make the compliant route the easiest one. Teams that use the platform's gateway, guardrails and logging get most controls by default and a faster review. Teams that go around the platform carry the full assessment burden. This does more for compliance than any policy document.

## Implementation roadmap and maturity model

Sequence the work so that enforcement and evidence exist before autonomy grows. A typical enterprise reaches a defensible baseline in about six months and a mature, audited programme in about a year. Each gate must be met before the next phase's agents go live.

&#91;embedded content: implementation roadmap · 4 phases, 3 gates\]

The durations are indicative for a mid-to-large enterprise with an existing ML platform; adjust them to your starting point and the number of agents in flight.

**Maturity model**

Use this to assess where you are today and to set a target level per risk tier. Tier 3 and 4 agents should not run in production below level 3.

| Level | Identity and access | Data protection | Enforcement | Evidence and assurance |
| --- | --- | --- | --- | --- |
| 1. Ad hoc | Shared service accounts, secrets in config | Raw data sent to models | Rules in prompts only | Application logs, if any |
| 2. Managed | Agent identities registered | PII redaction on main flows | Tool allowlists per agent | Central logs, inventory exists |
| 3. Defined | Delegated, user-scoped, short-lived tokens | Tokenization, ACL-filtered retrieval, residency routing | Gateway with policy as code, approval by tier | Tamper-evident audit trail, DPIA and red team per release |
| 4. Measured | Continuous access reviews for agents | Data lineage across memory, indexes and logs | Purpose binding and volume anomaly blocking | Automated control evidence, SIEM detections, drift alerts |
| 5. Optimised | Just-in-time access per task | Privacy-enhancing technologies where needed (for example confidential computing) | Adaptive policy based on telemetry | Independent assurance, autonomy raised on evidence |

## Lessons from the field

Most agent data incidents I have investigated were not clever attacks. They were ordinary shortcuts that nobody revisited once the pilot became production.

**Anti-patterns to stop early**

- **Policy in the prompt.** "You must not reveal PII" is guidance to the model, not a control. Regulators and auditors will ask where the rule is enforced.
- **The god-mode service account.** One credential with broad read access, shared by every user of the agent.
- **Index everything, filter later.** One vector store over SharePoint, Confluence and the CRM, with no document-level permissions.
- **Generic power tools.** run\_sql, run\_shell or http\_request exposed to an agent that reads untrusted content.
- **Logs as the leak.** Full prompts and responses with raw PII, kept forever in a widely readable observability tool.
- **Approval fatigue.** Human-in-the-loop on every action, so reviewers approve everything without reading.
- **Pilot exemption.** "It's only a pilot" on real customer data, with none of the controls, and still running a year later.
- **Unpinned dependencies.** Floating model versions and unvetted third-party tools or MCP servers that change behaviour without a release.

**Closing guidance**

Start with the gateway, delegated identity and the audit trail. Those three give you enforcement, attribution and evidence, which is what a regulator, an auditor or your own incident team will ask for first. Add guardrails and pseudonymisation next to shrink what can leak, and invest in the AgentOps gates so that the controls survive the hundredth release, not just the first.

Agents will keep getting more capable, and the temptation will be to give them more access to match. Resist expanding access faster than you expand control. Autonomy should be earned through evidence from evaluations, red teaming and production telemetry, one risk tier at a time.

## Sources

- [India's Digital Personal Data Protection Act: phased rollout and key compliance milestones](https://webiis10.mondaq.com/india/data-protection/1706878/indias-digital-personal-data-protection-act-phased-rollout-and-key-compliance-milestones) (AZB & Partners via Mondaq, November 2025)
- [EU AI Act update: Digital Omnibus finalizes 8 compliance changes](https://www.orrick.com/ja-JP/Insights/2026/07/EU-AI-Act-Update-Digital-Omnibus-Finalizes-8-Compliance-Changes) (Orrick, July 2026)
- [EU AI Act Omnibus agreement: postponed high-risk deadlines](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-) (Gibson Dunn, 2026)
- [EU AI Act update: provisional deal would delay high-risk AI rules](https://www.proskauer.com/insights/get-pdf/29886) (Proskauer, May 2026)
