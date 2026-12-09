"""Option A: hard-coded users + roles, PBKDF2 password hashes, signed JWT bearer tokens.
The role is NEVER read from the token - it is re-derived from the user table on every request."""
from __future__ import annotations

import hashlib
import hmac
import time

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_settings
from app.security.rbac import Role, User

_SALT = b"aurora-demo-salt"


def _hash(password: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), _SALT, 100_000).hex()


_USERS = {  # demo credentials (documented in README)
    "viewer": ("Vera Viewer", Role.VIEWER, _hash("viewer123")),
    "analyst": ("Anil Analyst", Role.ANALYST, _hash("analyst123")),
    "admin": ("Asha Admin", Role.ADMIN, _hash("admin123")),
}
_DUMMY = _hash("dummy")


def authenticate(username: str, password: str) -> User | None:
    record = _USERS.get(username)
    stored = record[2] if record else _DUMMY  # constant-ish time for unknown users
    ok = hmac.compare_digest(_hash(password), stored)
    return User(username=username, display_name=record[0], role=record[1]) if record and ok else None


def create_token(user: User) -> str:
    s = get_settings()
    return jwt.encode({"sub": user.username, "exp": int(time.time()) + s.jwt_ttl_s}, s.jwt_secret, algorithm="HS256")


_bearer = HTTPBearer(auto_error=False)


def current_user(cred: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> User:
    if cred is None:
        raise HTTPException(401, "Missing bearer token")
    try:
        sub = jwt.decode(cred.credentials, get_settings().jwt_secret, algorithms=["HS256"])["sub"]
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid or expired token")
    record = _USERS.get(sub)
    if not record:
        raise HTTPException(401, "Unknown user")
    return User(username=sub, display_name=record[0], role=record[1])
