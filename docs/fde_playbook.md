# Forward Deployed Engineering playbook: customizing Aegis for a client

This doc frames Aegis the way a forward deployed engineer would when
embedding with a specific customer - it's the artifact that ties the
whole system into a business narrative rather than just a tech stack.

## Discovery checklist (week 1)

- What systems hold the knowledge? (Confluence, Notion, SharePoint, Slack
  history) -> maps to `app/rag/ingest.py` connectors
- What actions do employees currently file tickets for? -> maps to new
  MCP tools in `app/mcp_servers/`
- What's the current resolution time and volume for the top 10 request
  types? -> baseline for the metrics in `app/metrics/product_metrics.py`
- Who are the subject matter experts who'll do HITL review in week 1?

## Customization steps

1. **Connectors**: swap `data/docs/*.md` ingestion for real connectors
   (Confluence API, Notion API, SharePoint Graph API). Keep the
   `DocMetadata` schema - it's what lets us exclude stale/unverified docs.
2. **Tools**: identify the 3-5 highest-volume actions (password resets,
   access requests, expense questions) and expose them as MCP tools with
   explicit confirmation steps for anything that changes state.
3. **Guardrails**: adjust `_OUT_OF_SCOPE_TOPICS` and PII patterns to the
   client's compliance requirements (e.g. HIPAA, GDPR-specific fields).
4. **HITL staffing**: for the first 2-4 weeks, route a higher fraction of
   traffic to human review (lower `CONFIDENCE_THRESHOLD`) while the eval
   set builds up from real approved answers, then tighten it.
5. **Success metric**: agree on one north-star metric with the client
   before go-live - usually deflection rate or median time-to-resolution
   - and report it weekly using `product_metrics.py`.

## What "done" looks like for a pilot

- Deflection rate above an agreed threshold (commonly 30-50% for a first
  pilot) without an increase in escalation complaints
- Eval set has grown from HITL-approved answers to 50+ real examples
- Client team can independently add a new doc source or MCP tool without
  engineering support
