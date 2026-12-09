"""Tool registry = the single choke point for tool execution.

Every call passes through: existence check -> RBAC (permission) -> pydantic parameter validation ->
approval gate (write tools) -> timeout -> structured result + audit log.
The LLM only *sees* tools its role may use (least privilege), but this layer re-checks anyway, so even a
prompt-injected or hallucinated call to a forbidden tool cannot execute."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import structlog
from langsmith import traceable
from pydantic import BaseModel, ValidationError

from app.security.rbac import Permission, PermissionDenied, User
from app.tools.mcp_client import MCPError

log = structlog.get_logger()


class ApprovalRequired(Exception):
    def __init__(self, tool: str, args: dict, risk: str) -> None:
        super().__init__(f"{tool} requires human approval")
        self.tool, self.tool_args, self.risk = tool, args, risk


@dataclass
class ToolContext:
    user: User
    services: Any
    evidence: list[dict] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)


@dataclass
class ToolSpec:
    name: str
    description: str
    permission: Permission
    schema: type[BaseModel]
    handler: Callable[[ToolContext, Any], Awaitable[dict]]
    requires_approval: bool = False
    risk: str = "read-only"
    timeout_s: float | None = None


class ToolRegistry:
    def __init__(self, default_timeout_s: float) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.default_timeout_s = default_timeout_s

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def visible_to(self, user: User) -> list[ToolSpec]:
        return [t for t in self._tools.values() if user.can(t.permission)]

    def describe_for(self, user: User) -> str:
        lines = []
        for t in self.visible_to(user):
            props = t.schema.model_json_schema().get("properties", {})
            args = ", ".join(f"{k}:{v.get('type', 'enum')}" for k, v in props.items())
            lines.append(f"- {t.name}({args}): {t.description}" + (" [requires approval]" if t.requires_approval else ""))
        return "\n".join(lines)

    @traceable(run_type="tool", name="tool.execute",
               process_inputs=lambda i: {"tool": i.get("name"), "args": i.get("args"),
                                         "user": getattr(i.get("user"), "username", None), "approved": i.get("approved")})
    async def execute(self, user: User, name: str, args: dict, ctx: ToolContext, *, approved: bool = False) -> dict:
        spec = self._tools.get(name)
        if spec is None:
            return {"tool": name, "ok": False, "error_code": "unknown_tool", "error": f"Unknown tool '{name}'"}
        if not user.can(spec.permission):
            log.warning("tool_denied", user=user.username, role=user.role.value, tool=name)
            raise PermissionDenied(f"role '{user.role.value}' may not use tool '{name}'")
        try:
            parsed = spec.schema.model_validate(args or {})
        except ValidationError as exc:
            return {"tool": name, "ok": False, "error_code": "invalid_arguments",
                    "error": "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())[:300]}
        if spec.requires_approval and not approved:
            raise ApprovalRequired(name, parsed.model_dump(), spec.risk)
        started = time.perf_counter()
        try:
            data = await asyncio.wait_for(spec.handler(ctx, parsed), spec.timeout_s or self.default_timeout_s)
            result = {"tool": name, "ok": True, "data": data}
        except asyncio.TimeoutError:
            result = {"tool": name, "ok": False, "error_code": "timeout", "error": "tool timed out"}
        except MCPError as exc:
            result = {"tool": name, "ok": False, "error_code": "mcp_unavailable", "error": str(exc)[:300]}
        except Exception as exc:
            log.exception("tool_failed", tool=name)
            result = {"tool": name, "ok": False, "error_code": "tool_error", "error": f"{type(exc).__name__}: {exc}"[:300]}
        result["ms"] = int((time.perf_counter() - started) * 1000)
        log.info("tool_executed", user=user.username, tool=name, ok=result["ok"], approved=approved, ms=result["ms"])
        return result
