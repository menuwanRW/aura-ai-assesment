"""Concrete tools + their validated parameter schemas."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.security.rbac import Permission
from app.tools.analysis import run_analysis
from app.tools.registry import ToolContext, ToolRegistry, ToolSpec

DocType = Literal["incident", "runbook", "architecture", "product_spec", "policy", "meeting_notes"]
Slug = Field(default=None, pattern=r"^[a-z0-9-]{2,40}$")
IsoDate = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class KnowledgeSearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300)
    department: str | None = Slug
    document_type: DocType | None = None
    since: str | None = IsoDate
    top_k: int = Field(default=6, ge=1, le=10)


class AnalysisArgs(BaseModel):
    op: Literal["count_by", "top_n", "stats", "trend_by_month", "group_avg"]
    field: str = Field(pattern=r"^[a-z_]{1,40}$")
    source: Literal["evidence", "last_tool", "inline"] = "last_tool"
    data: list[dict] | None = Field(default=None, max_length=500)
    n: int = Field(default=5, ge=1, le=20)
    value_field: str | None = Field(default=None, pattern=r"^[a-z_]{1,40}$")


class EmployeeArgs(BaseModel):
    query: str = Field(min_length=2, max_length=80)


class ServiceArgs(BaseModel):
    name: str | None = Slug


class IncidentArgs(BaseModel):
    service: str | None = Slug
    severity: Literal["SEV1", "SEV2", "SEV3"] | None = None
    since: str | None = IsoDate
    limit: int = Field(default=25, ge=1, le=50)


class TicketArgs(BaseModel):
    service: str = Field(pattern=r"^[a-z0-9-]{2,40}$")
    title: str = Field(min_length=5, max_length=120)
    severity: Literal["SEV1", "SEV2", "SEV3"]


class NoArgs(BaseModel):
    pass


async def _knowledge_search(ctx: ToolContext, a: KnowledgeSearchArgs) -> dict:
    res = await ctx.services.retriever.search(a.query, ctx.user, department=a.department,
                                              document_type=a.document_type, since=a.since, top_k=a.top_k)
    return {"backend": res.backend, "items": [h.to_dict(trim=300) for h in res.hits], "_evidence": [h.to_dict() for h in res.hits]}


async def _analysis(ctx: ToolContext, a: AnalysisArgs) -> dict:
    if a.source == "inline":
        items = a.data or []
    elif a.source == "evidence":
        items = ctx.evidence
    else:
        prev = next((r for r in reversed(ctx.tool_results) if r.get("ok") and r["tool"] != "python_analysis"), None)
        items = (prev or {}).get("data", {}).get("items", []) if prev else []
    if not items:
        raise ValueError("no data available for analysis (call a data tool first)")
    return run_analysis(a.op, items, a.field, a.n, a.value_field)


def _mcp(tool: str):
    async def handler(ctx: ToolContext, a: BaseModel) -> dict:
        return await ctx.services.mcp.call(tool, a.model_dump(exclude_none=True))
    return handler


async def _reindex(ctx: ToolContext, a: NoArgs) -> dict:
    return await ctx.services.reindex()


def build_registry(default_timeout_s: float) -> ToolRegistry:
    r = ToolRegistry(default_timeout_s)
    r.register(ToolSpec("knowledge_search", "Hybrid search over indexed documents (filters: department, document_type, since).",
                        Permission.SEARCH, KnowledgeSearchArgs, _knowledge_search))
    r.register(ToolSpec("python_analysis", "Structured analytics (count_by, top_n, stats, trend_by_month, group_avg) over tool output or evidence.",
                        Permission.ANALYTICS, AnalysisArgs, _analysis))
    r.register(ToolSpec("employee_lookup", "Employee directory search (MCP).", Permission.MCP_READ, EmployeeArgs, _mcp("employee_lookup")))
    r.register(ToolSpec("service_catalog", "Service catalog: owner team, tier, on-call, runbooks (MCP).", Permission.MCP_READ, ServiceArgs, _mcp("service_catalog")))
    r.register(ToolSpec("incident_records", "Structured incident records with root_cause_category, severity, date, duration (MCP).",
                        Permission.MCP_READ, IncidentArgs, _mcp("incident_records")))
    r.register(ToolSpec("create_incident_ticket", "Open a new incident ticket (MCP write).", Permission.ADMIN_TOOLS, TicketArgs,
                        _mcp("create_incident_ticket"), requires_approval=True, risk="write: creates a ticket and may page on-call"))
    r.register(ToolSpec("reindex_knowledge_base", "Rebuild and re-upload the search index.", Permission.ADMIN_TOOLS, NoArgs, _reindex,
                        requires_approval=True, risk="admin: rewrites the vector index", timeout_s=120))
    return r
