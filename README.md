# experiments-llm

Reference code for the LLM engineering posts on [ingelenz.com](https://www.ingelenz.com/blog). Each post makes a
design argument; each package here runs that design end to end on a local model and reports what it measured,
including what went wrong while building it.

Everything runs locally with [Ollama](https://ollama.com) and [LangGraph](https://www.langchain.com/langgraph). No
API keys, no hosted services.

## Experiments

| Experiment | Blog post | What it shows |
|---|---|---|
| [`self_correcting_rag`](src/app/self_correcting_rag/) | [Self-Correcting RAG in Production](https://www.ingelenz.com/blog/self-correcting-rag-in-production) | One request budget instead of per-loop retries; permission-filtered hybrid retrieval; claim-level grounding checks that strip or regenerate; defined endings when the answer isn't in the documents |
| [`template_extraction`](src/app/template_extraction/) | [Beyond the Context Window](https://www.ingelenz.com/blog/beyond-the-context-window) | Splitting a multi-invoice PDF, extracting section by section with vendor templates, stitching long tables by row id, and validating every result against the invoice's own totals |
| [`deterministic_agents`](src/app/deterministic_agents/) | Building Deterministic Agents ([draft](blog/building-deterministic-agents.html)) | An orchestrator–worker agent where code owns every decision that doesn't need judgment: catalog plans, frozen and hashed plans, typed hand-offs, pinned inputs, one run budget, targeted retries, three endings, and a trace tape that replays a run without the model |
| [`agent_data_protection`](src/app/agent_data_protection/) | Data Protection and Compliance Architecture for Agentic AI Systems ([post](https://www.ingelenz.com/blog/data-protection-agentic-ai); follow-up: Determinism Is a Data Protection Control, [draft](blog/determinism-data-protection.html)) | One support agent built five ways and attacked eight ways: delegated identity (agent ∩ user), PII tokenization with Aadhaar/PAN/UPI detection, a policy gateway with egress rules and human approval, ACL-filtered retrieval, a hash-chained audit trail and an answer verifier where advice must cite a trusted source; leaks scored in code |

Each package has its own README with run commands, the sample data, results measured on the hardware below,
lessons learned and limits.

## Quick start

```bash
git clone https://github.com/vishalmkatkar/experiments-llm.git
cd experiments-llm
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

ollama pull qwen2.5:7b           # all experiments
ollama pull nomic-embed-text     # self_correcting_rag only
ollama pull llama3.2:3b          # deterministic_agents judge

cd src
../.venv/bin/python -m app.self_correcting_rag.main
../.venv/bin/python -m app.template_extraction.main --fast
../.venv/bin/python -m app.deterministic_agents.main
../.venv/bin/python -m app.agent_data_protection.main
```

Every example runs from `src/` as a module. Sample data is generated with fixed seeds and committed, so results can be
compared against the ground truth files in each package's `samples/` folder.

## Repository layout

```
blog/                         the posts as standalone HTML
src/app/
  self_correcting_rag/        RAG with budgets, grading bands and grounding checks
  template_extraction/        template-guided, section-wise PDF extraction
  deterministic_agents/       deterministic orchestrator-worker agent with record and replay
  agent_data_protection/      five-layer data protection for an agent, measured against attacks
self_correcting_rag.txt       Mermaid source for the RAG architecture diagram
requirements.txt              pinned dependencies for all examples
```

## Environment

All results in the package READMEs were measured on an Apple M1 with 16 GB of RAM, running `qwen2.5:7b` through
Ollama at about 5 tokens per second. Long runs take minutes, not seconds; on a faster machine or a hosted model the
same runs take a fraction of the time.

- Python 3.11
- Ollama with `qwen2.5:7b`, `nomic-embed-text` and `llama3.2:3b`
- Dependencies pinned in [`requirements.txt`](requirements.txt)

## Related

Classical ML and MLOps experiments, starting with a fleet anomaly detection series on Apache Spark and MLflow, live in
the sibling repository [experiments-ml](https://github.com/vishalmkatkar/experiments-ml).

## License

[Apache License 2.0](LICENSE)
