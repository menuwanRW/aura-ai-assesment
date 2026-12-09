"""Role-based access control: roles -> permissions (what tools) and roles -> clearance (what documents)."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class Role(str, Enum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMIN = "admin"


class Permission(str, Enum):
    CHAT = "chat"
    SEARCH = "search"
    ANALYTICS = "analytics"
    MCP_READ = "mcp_read"
    ADMIN_TOOLS = "admin_tools"


ROLE_PERMISSIONS: dict[Role, set[Permission]] = {
    Role.VIEWER: {Permission.CHAT, Permission.SEARCH},
    Role.ANALYST: {Permission.CHAT, Permission.SEARCH, Permission.ANALYTICS, Permission.MCP_READ},
    Role.ADMIN: set(Permission),
}
ACCESS_LEVELS = ["public", "internal", "confidential", "restricted"]
ROLE_CLEARANCE = {Role.VIEWER: "internal", Role.ANALYST: "confidential", Role.ADMIN: "restricted"}


class PermissionDenied(Exception):
    pass


class User(BaseModel):
    username: str
    display_name: str
    role: Role

    def can(self, perm: Permission) -> bool:
        return perm in ROLE_PERMISSIONS[self.role]

    @property
    def access_levels(self) -> list[str]:
        return ACCESS_LEVELS[: ACCESS_LEVELS.index(ROLE_CLEARANCE[self.role]) + 1]
