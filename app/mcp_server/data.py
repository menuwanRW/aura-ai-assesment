"""Dummy enterprise data. Single source of truth shared by the MCP server AND the document generator,
so the mock incident *documents* and the incident *records* (MCP) are consistent."""
from __future__ import annotations

EMPLOYEES = [
    {"id": "E1001", "name": "Nimali Perera", "title": "Head of Payments Engineering", "team": "payments", "email": "nimali.perera@aurora-bank.example"},
    {"id": "E1002", "name": "Kasun Fernando", "title": "Senior SRE", "team": "platform", "email": "kasun.fernando@aurora-bank.example"},
    {"id": "E1003", "name": "Dilani Jayawardena", "title": "Security Architect", "team": "security", "email": "dilani.j@aurora-bank.example"},
    {"id": "E1004", "name": "Ruwan Silva", "title": "Product Owner - Cards", "team": "retail", "email": "ruwan.silva@aurora-bank.example"},
    {"id": "E1005", "name": "Anjali Wickramasinghe", "title": "Compliance Manager", "team": "compliance", "email": "anjali.w@aurora-bank.example"},
    {"id": "E1006", "name": "Tharindu Gamage", "title": "Staff Engineer - Payments", "team": "payments", "email": "tharindu.g@aurora-bank.example"},
    {"id": "E1007", "name": "Hiruni De Silva", "title": "Incident Commander", "team": "platform", "email": "hiruni.ds@aurora-bank.example"},
]

SERVICES = [
    {"name": "payment-gateway", "owner_team": "payments", "tier": 1, "oncall": "E1006", "runbooks": ["RB-001", "RB-002", "RB-003", "RB-005"]},
    {"name": "card-switch", "owner_team": "payments", "tier": 1, "oncall": "E1001", "runbooks": ["RB-001", "RB-004"]},
    {"name": "mobile-banking-api", "owner_team": "retail", "tier": 2, "oncall": "E1004", "runbooks": ["RB-005"]},
    {"name": "auth-service", "owner_team": "security", "tier": 1, "oncall": "E1003", "runbooks": ["RB-003"]},
    {"name": "fraud-engine", "owner_team": "security", "tier": 1, "oncall": "E1003", "runbooks": ["RB-006"]},
    {"name": "notification-service", "owner_team": "retail", "tier": 3, "oncall": "E1004", "runbooks": []},
]

CATEGORY = {
    "db_connection_pool_exhaustion": dict(
        symptom="payment authorisation failures and timeouts",
        root_cause="The database client connection pool was sized for average load. A slow query triggered a retry storm that exhausted every connection, so authorisations queued and timed out.",
        resolution="Pool recycled, the slow query was killed and retries were rate-limited. Capacity returned in stages.",
        followup="Resize pool with headroom, add pool-saturation alert at 80%, add retry jitter and a query timeout."),
    "expired_certificate": dict(
        symptom="mutual-TLS handshake failures to a downstream scheme",
        root_cause="A mutual-TLS certificate to the downstream payment scheme expired because the renewal reminder was sent to a decommissioned mailbox.",
        resolution="Certificate re-issued and deployed via the certificate renewal runbook.",
        followup="Move expiry monitoring to the observability stack with 30/14/7-day alerts and a team distribution list."),
    "gateway_timeout": dict(
        symptom="elevated card authorisation latency and declines",
        root_cause="The external card network gateway degraded. Our client used a 30 s timeout with no circuit breaker, holding threads until timeout and starving healthy traffic.",
        resolution="Traffic shifted to the secondary acquirer route and timeouts lowered temporarily.",
        followup="Introduce a circuit breaker, 3 s timeout with hedged retries, and a synthetic probe for the external gateway."),
    "kafka_consumer_lag": dict(
        symptom="payment status events delayed; customers saw pending transfers",
        root_cause="A consumer group rebalance loop after a partition increase delayed payment-status events.",
        resolution="Consumers restarted with static membership; lag drained within the hour.",
        followup="Enable cooperative rebalancing and static membership; alert on consumer lag above 60 s."),
    "bad_config_deploy": dict(
        symptom="a share of payments routed to an unprovisioned region",
        root_cause="A routing-weight configuration change was promoted to production without canary validation.",
        resolution="Configuration rolled back using the safe rollback runbook.",
        followup="Mandatory canary stage for configuration changes and config schema validation in CI."),
    "token_signing_key_rotation_failure": dict(
        symptom="customers unable to authenticate",
        root_cause="A signing key rotation job published the new key after tokens were already signed with it.",
        resolution="Key set republished and caches flushed.",
        followup="Publish-before-sign ordering enforced and covered by an integration test."),
    "cdn_cache_misconfiguration": dict(
        symptom="stale account balances shown in the mobile app",
        root_cause="A CDN rule cached authenticated API responses for 5 minutes.",
        resolution="Cache rule removed and the cache purged.",
        followup="Default no-store for authenticated routes and a config lint check."),
    "model_threshold_misconfig": dict(
        symptom="spike in false-positive fraud declines",
        root_cause="A fraud model score threshold was set to a staging value during a release.",
        resolution="Threshold restored and affected customers re-authorised.",
        followup="Separate threshold config per environment with an approval step."),
    "sms_provider_outage": dict(
        symptom="OTP and alert SMS not delivered",
        root_cause="The primary SMS provider suffered a regional outage and failover was not automatic.",
        resolution="Manual failover to the secondary provider.",
        followup="Automatic provider failover and delivery-rate alerting."),
}

# (id, date, service, department, severity, category, duration_min, owner, access_level)
_INC = [
    ("INC-2025-003", "2025-02-11", "payment-gateway", "payments", "SEV2", "db_connection_pool_exhaustion", 47, "E1006", "internal"),
    ("INC-2025-011", "2025-03-27", "payment-gateway", "payments", "SEV1", "expired_certificate", 95, "E1002", "internal"),
    ("INC-2025-019", "2025-05-08", "card-switch", "payments", "SEV2", "gateway_timeout", 62, "E1001", "internal"),
    ("INC-2025-024", "2025-06-14", "payment-gateway", "payments", "SEV3", "bad_config_deploy", 28, "E1006", "internal"),
    ("INC-2025-028", "2025-06-30", "auth-service", "security", "SEV2", "token_signing_key_rotation_failure", 41, "E1003", "internal"),
    ("INC-2025-031", "2025-07-02", "payment-gateway", "payments", "SEV1", "db_connection_pool_exhaustion", 118, "E1006", "internal"),
    ("INC-2025-037", "2025-08-19", "card-switch", "payments", "SEV2", "kafka_consumer_lag", 73, "E1002", "internal"),
    ("INC-2025-044", "2025-09-23", "payment-gateway", "payments", "SEV2", "gateway_timeout", 55, "E1001", "internal"),
    ("INC-2025-052", "2025-11-05", "payment-gateway", "payments", "SEV3", "bad_config_deploy", 33, "E1006", "internal"),
    ("INC-2026-004", "2026-01-16", "payment-gateway", "payments", "SEV1", "db_connection_pool_exhaustion", 134, "E1006", "internal"),
    ("INC-2026-009", "2026-02-24", "card-switch", "payments", "SEV2", "expired_certificate", 66, "E1002", "internal"),
    ("INC-2026-012", "2026-03-18", "mobile-banking-api", "retail", "SEV3", "cdn_cache_misconfiguration", 52, "E1004", "internal"),
    ("INC-2026-015", "2026-04-09", "payment-gateway", "payments", "SEV2", "kafka_consumer_lag", 81, "E1002", "internal"),
    ("INC-2026-019", "2026-05-21", "fraud-engine", "security", "SEV1", "model_threshold_misconfig", 39, "E1003", "confidential"),
    ("INC-2026-021", "2026-06-30", "payment-gateway", "payments", "SEV1", "gateway_timeout", 102, "E1001", "internal"),
    ("INC-2026-027", "2026-08-12", "payment-gateway", "payments", "SEV2", "bad_config_deploy", 44, "E1006", "internal"),
    ("INC-2026-030", "2026-09-02", "notification-service", "retail", "SEV3", "sms_provider_outage", 120, "E1004", "internal"),
    ("INC-2026-033", "2026-10-07", "payment-gateway", "payments", "SEV3", "db_connection_pool_exhaustion", 36, "E1006", "internal"),
]


def _build_incidents() -> list[dict]:
    out = []
    for (iid, date, svc, dept, sev, cat, dur, owner, access) in _INC:
        c = CATEGORY[cat]
        out.append({
            "id": iid, "title": f"{svc}: {c['symptom']}", "service": svc, "department": dept,
            "severity": sev, "date": date, "root_cause_category": cat, "root_cause": c["root_cause"],
            "resolution": c["resolution"], "followup": c["followup"], "duration_min": dur,
            "impact_failed_transactions": dur * 120 if dept == "payments" else 0,
            "owner": owner, "access_level": access, "status": "closed",
        })
    return out


INCIDENTS = _build_incidents()
