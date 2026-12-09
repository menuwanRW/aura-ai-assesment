import os
import tempfile

import pytest

_tmp = tempfile.mkdtemp(prefix="aura-test-")
os.environ.update(DATA_DIR=_tmp, LLM_PROVIDER="mock", PINECONE_API_KEY="", LANGSMITH_TRACING="false",
                  RATE_LIMIT_CAPACITY="3", RATE_LIMIT_REFILL_PER_S="0.01")


@pytest.fixture(scope="session")
async def services():
    from app.config import get_settings
    from app.services import build_services, set_services
    get_settings.cache_clear()
    svc = await build_services(get_settings())
    set_services(svc)
    return svc


def user(role: str):
    from app.security.rbac import Role, User
    return User(username=role, display_name=role.title(), role=Role(role))
