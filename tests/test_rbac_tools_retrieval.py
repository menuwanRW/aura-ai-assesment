import pytest

from app.rlm.sandbox import validate_plan
from app.security.rbac import PermissionDenied
from app.tools.registry import ApprovalRequired, ToolContext
from tests.conftest import user


async def test_viewer_cannot_use_mcp_tool(services):
    v = user("viewer")
    with pytest.raises(PermissionDenied):
        await services.tools.execute(v, "employee_lookup", {"query": "payments"}, ToolContext(v, services))


async def test_admin_write_tool_requires_approval(services):
    a = user("admin")
    with pytest.raises(ApprovalRequired):
        await services.tools.execute(a, "create_incident_ticket",
                                     {"service": "payment-gateway", "title": "Test ticket", "severity": "SEV3"}, ToolContext(a, services))


async def test_invalid_tool_params_rejected(services):
    a = user("analyst")
    res = await services.tools.execute(a, "incident_records", {"severity": "SEV9"}, ToolContext(a, services))
    assert not res["ok"] and res["error_code"] == "invalid_arguments"


async def test_analyst_mcp_call_works(services):
    a = user("analyst")
    res = await services.tools.execute(a, "service_catalog", {"name": "payment-gateway"}, ToolContext(a, services))
    assert res["ok"] and res["data"]["items"][0]["name"] == "payment-gateway"


async def test_rbac_filters_documents_at_retrieval(services):
    q = "fraud engine score thresholds rule weights"
    viewer = await services.retriever.search(q, user("viewer"), top_k=10)
    admin = await services.retriever.search(q, user("admin"), top_k=10)
    assert all(h.metadata["access_level"] in {"public", "internal"} for h in viewer.hits)
    assert any(h.metadata["access_level"] == "restricted" for h in admin.hits)


async def test_hybrid_finds_relevant_incident(services):
    res = await services.retriever.search("connection pool exhaustion payment authorisation", user("viewer"), top_k=5)
    assert res.hits and any("pool" in h.text.lower() for h in res.hits[:3])


async def test_pinecone_failure_degrades_to_local(services):
    class Broken:
        name = "pinecone"
        class embedder:  # noqa: N801
            @staticmethod
            async def embed_query(_): raise RuntimeError("vendor down")
    from app.retrieval.hybrid import HybridRetriever
    r = HybridRetriever(services.settings, services.catalog, services.sparse, services.local_store, Broken())
    res = await r.search("kafka consumer lag", user("viewer"))
    assert res.hits and res.degraded and res.backend == "local"


@pytest.mark.parametrize("code,ok", [
    ("import os\nFINAL('x')", False),
    ("x = ().__class__\nFINAL('x')", False),
    ("while True:\n    pass\nFINAL('x')", False),
    ("open('/etc/passwd')\nFINAL('x')", False),
    ("h = search(QUESTION)\nFINAL('ok', {})", True),
])
def test_rlm_sandbox(code, ok):
    assert validate_plan(code)[0] is ok
