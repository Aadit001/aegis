"""
Hand-built MCP server exposing internal tools to any MCP-compatible client
(Claude, Claude Code, or Aegis's own tool-calling agent).

Run standalone: python -m app.mcp_servers.internal_tools_server

Tools exposed:
  - search_wiki(query): search the internal knowledge base
  - check_system_status(system): check live status of an internal system
  - create_ticket(summary, description, priority): file a support ticket
"""
from __future__ import annotations

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from app.rag.retriever import HybridRetriever

server = Server("aegis-internal-tools")
_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


# Fake system status store for the demo - swap for a real status API.
_SYSTEM_STATUS = {
    "vpn": "operational",
    "email": "operational",
    "hr-portal": "degraded (slow logins reported since 09:00 UTC)",
}

# In-memory ticket store for the demo - swap for Zendesk/Jira/etc.
_TICKETS: list[dict] = []


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="search_wiki",
            description="Search internal company documentation for an answer.",
            inputSchema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
        Tool(
            name="check_system_status",
            description="Check the live operational status of an internal system (e.g. vpn, email, hr-portal).",
            inputSchema={
                "type": "object",
                "properties": {"system": {"type": "string"}},
                "required": ["system"],
            },
        ),
        Tool(
            name="create_ticket",
            description="File a support ticket on the employee's behalf.",
            inputSchema={
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "description": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                },
                "required": ["summary", "description", "priority"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "search_wiki":
        chunks = get_retriever().retrieve(arguments["query"], k=3)
        text = "\n\n".join(f"[{c.doc_id}] {c.text[:300]}" for c in chunks) or "No results found."
        return [TextContent(type="text", text=text)]

    if name == "check_system_status":
        system = arguments["system"].lower()
        status = _SYSTEM_STATUS.get(system, "unknown system")
        return [TextContent(type="text", text=f"{system}: {status}")]

    if name == "create_ticket":
        ticket_id = f"AEG-{len(_TICKETS) + 1001}"
        _TICKETS.append({"id": ticket_id, **arguments})
        return [TextContent(type="text", text=f"Ticket {ticket_id} created with priority {arguments['priority']}.")]

    raise ValueError(f"Unknown tool: {name}")


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
