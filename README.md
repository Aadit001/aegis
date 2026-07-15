# Aegis — Enterprise Knowledge & Operations Copilot

Aegis is a multi-agent AI copilot that answers employee questions over
internal docs, files tickets, and checks live system status — built the
way a real AI platform team would ship it, not as a single prompt-and-
response demo.

It's one system with every layer of the modern AI engineering stack
visible and working: retrieval, agentic reasoning, tool calling, guardrails,
human review, evaluation, and product metrics.

**Live control room UI** — every layer below has a corresponding tab in
the app where you can see it run, not just read about it.

---

## Why this project exists

Most portfolio projects are a single Streamlit chatbot wrapping one API
call. Aegis is designed to demonstrate depth across the full lifecycle of
building and operating an AI system in production:

| Skill area | Where it lives | What it does |
|---|---|---|
| LLMs & Foundation Models | `app/orchestrator/model_router.py` | Routes queries to a small/fast model or a large/reasoning model based on complexity |
| Prompt Engineering & LLMOps | `app/prompts/` | Prompts are versioned YAML files with changelogs, not hardcoded strings — loaded via a registry |
| RAG & Vector Databases | `app/rag/ingest.py`, `retriever.py` | Chunk → embed → store in Chroma; hybrid semantic + BM25 keyword search |
| Agentic RAG & AI Agents | `app/agents/retrieval_agent.py` | Decomposes multi-part questions into sub-queries, retries retrieval if context is thin |
| MCP & Tool Calling | `app/mcp_servers/internal_tools_server.py` | Hand-built MCP server exposing `search_wiki`, `check_system_status`, `create_ticket` |
| OKF & Knowledge Management | `app/rag/knowledge_schema.py` | Every doc chunk carries owner, freshness, and confidence metadata; stale/low-confidence docs are excluded from retrieval automatically |
| Forward Deployed Engineering | `docs/fde_playbook.md` | A discovery-to-pilot playbook for customizing Aegis at a real client |
| Harness Engineering & Agent Orchestration | `app/orchestrator/harness.py` | Hand-rolled plan → act → observe → retry loop with guardrail and HITL gates — not a black-box framework |
| AI Evaluation & Monitoring | `app/eval/regression_runner.py` | LLM-as-judge regression testing against a versioned eval set |
| Responsible AI & Guardrails | `app/guardrails/checks.py` | Input injection detection + output PII redaction |
| Human-in-the-Loop Systems | `app/hitl/review_queue.py` | Low-confidence/high-risk answers get queued for human approval; approved answers feed back into the eval set |
| AI Product Metrics & Experimentation | `app/metrics/product_metrics.py` | Deflection rate tracking + a from-scratch two-proportion z-test for A/B comparisons |

---

## Architecture
User → Chat UI → Orchestrator (harness) → [Retrieval Agent | Tool Agent | Ticket Agent]
│                          │
Guardrails Layer          MCP Servers (tools)
│                          │
Eval / Monitoring          Vector DB + Knowledge Schema
│
Human Review Queue (HITL)
│
Metrics Dashboard
**Request flow, step by step:**

1. **Input guardrail** checks the query for prompt injection or out-of-scope topics before any model is called
2. **Model router** classifies the query (`simple_lookup`, `multi_step`, `action`) and picks a small or large model accordingly
3. **Agentic retrieval** decomposes the query if needed, runs hybrid search against the vector DB, and does a second retrieval pass if the first result is thin
4. **Output guardrail** redacts PII before anything is shown to the user
5. **HITL gate** intercepts low-confidence answers or state-changing actions (e.g. filing a ticket) and routes them to a human review queue instead of sending them automatically
6. Every step is logged, feeding both the **eval harness** (regression testing) and the **product metrics** dashboard (deflection rate, escalation rate)

---

## Run it

```bash
git clone <your-repo-url>
cd aegis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# add your OpenRouter key: https://openrouter.ai/keys

python -m app.rag.ingest data/docs   # build the initial vector index
streamlit run app/ui/streamlit_app.py
```

Models are served through [OpenRouter](https://openrouter.ai) on its free
tier (`meta-llama/llama-3.3-70b-instruct:free`, `deepseek/deepseek-chat:free`
by default) so the whole thing runs at zero cost. All model calls go
through one client (`app/orchestrator/llm_client.py`) — swap providers by
editing that single file.

### CLI alternative

```bash
python -m app.main "How do I request VPN access?"
```

---

## What's in the control room UI

| Tab | What it shows |
|---|---|
| 💬 Chat | Full pipeline live — ask a question, watch the trace, see guardrail/HITL flags fire in real time |
| 📚 Knowledge Base | Upload a document and watch it get chunked, embedded, and indexed with OKF metadata (owner, freshness, confidence). Excluded-from-retrieval status updates automatically for stale docs |
| 🧭 Model Routing & Prompts | Test the router live; browse versioned prompts and their changelogs |
| 🛡️ Guardrails | Test the input/output guardrails directly with your own text |
| 🧑‍💼 Human Review | See the live HITL queue, approve or reject pending items, watch approvals feed the eval set |
| 📊 Eval & Metrics | Run the regression eval suite; run an A/B significance test on two hypothetical resolution rates |
| 🔧 MCP Tools | See the tool schemas exposed by the hand-built MCP server |

---

## Repo layout
app/
orchestrator/     # harness (plan → act → observe → retry), model router, shared LLM client
agents/           # agentic retrieval agent with query decomposition
mcp_servers/       # hand-built MCP server exposing internal tools
rag/              # ingestion, hybrid search, OKF knowledge schema
guardrails/       # input/output safety checks
eval/             # regression eval harness + structured event logging
hitl/             # human review queue
metrics/          # product metrics + A/B test stats
prompts/          # versioned prompt templates + registry
ui/               # Streamlit control room
tests/              # offline unit tests (guardrails, metrics — no API key needed)
data/docs/          # sample internal docs for the retrieval demo
docs/fde_playbook.md # client-facing customization playbook

## Tests

```bash
python -m pytest tests/ -v
```
Runs offline — no API key required, covers guardrails and A/B stats logic.

---

## How to talk about this project in an interview

**30-second version:** "I built a multi-agent enterprise copilot — the
kind of system an AI platform team would actually ship. It routes queries
between cheap and expensive models based on complexity, retrieves from a
vector DB with metadata-aware knowledge management, calls internal tools
through a hand-built MCP server, and gates any low-confidence or
state-changing response through human review before it goes out. Every
layer is instrumented — I can show you the eval harness, the guardrails
catching a prompt injection attempt, and a live metrics dashboard."

**If asked "what was the hardest part":** the harness — building the
retry/timeout/guardrail/HITL control loop by hand instead of using a
framework, so I actually understand what's happening instead of trusting
a black box. Point to `app/orchestrator/harness.py`.

**If asked "how would this be different in production":** swap the local
Chroma DB for a managed vector store, swap the in-memory ticket store in
the MCP server for a real Zendesk/Jira integration, and read
`docs/fde_playbook.md` — it's written as the actual customization plan
for a first client pilot.
