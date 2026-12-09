"""Simple MCP server (stdio) exposing dummy enterprise data.
Run standalone:  python -m app.mcp_server.server
The agent spawns it per call through app/tools/mcp_client.py (process isolation: a crash only fails one call).
NOTE: never print to stdout here - stdout is the MCP transport."""
from __future__ import annotations

import itertools
import re

from mcp.server.fastmcp import FastMCP

from app.mcp_server.data import EMPLOYEES, INCIDENTS, SERVICES

mcp = FastMCP("aurora-enterprise-data")
_ticket_seq = itertools.count(9001)
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    return set(_TOKEN.findall(s.lower()))


@mcp.tool()
def employee_lookup(query: str) -> dict:
    """Search the employee directory by name, title, team or id."""
    q = _tokens(query) - {"who", "is", "the", "of", "a", "an", "what", "owner", "owns", "for"}
    scored = []
    for e in EMPLOYEES:
        hay = _tokens(" ".join([e["id"], e["name"], e["title"], e["team"]]))
        score = len(q & hay)
        if score:
            scored.append((score, e))
    scored.sort(key=lambda x: -x[0])
    return {"items": [e for _, e in scored[:5]]}


@mcp.tool()
def service_catalog(name: str | None = None) -> dict:
    """List services (or one service) with owner team, tier, on-call engineer and runbooks."""
    items = [s for s in SERVICES if not name or s["name"] == name]
    return {"items": items}


@mcp.tool()
def incident_records(service: str | None = None, severity: str | None = None,
                     since: str | None = None, limit: int = 25) -> dict:
    """Query structured incident records (the system of record behind the incident reports)."""
    items = [i for i in INCIDENTS
             if (not service or i["service"] == service)
             and (not severity or i["severity"] == severity)
             and (not since or i["date"] >= since)]
    items.sort(key=lambda i: i["date"], reverse=True)
    return {"items": items[: max(1, min(limit, 50))]}


@mcp.tool()
def create_incident_ticket(service: str, title: str, severity: str) -> dict:
    """WRITE operation: open a new incident ticket. (The agent gates this behind admin RBAC + human approval.)"""
    if severity not in {"SEV1", "SEV2", "SEV3"}:
        raise ValueError("invalid severity")
    return {"item": {"ticket_id": f"TCK-{next(_ticket_seq)}", "service": service, "title": title[:120],
                     "severity": severity, "status": "open"}}


if __name__ == "__main__":
    mcp.run()
