"""Generate the mock corpus (incident reports, runbooks, architecture, specs, policies, meeting notes).
Usage: python -m scripts.generate_docs"""
from __future__ import annotations

import sys
from pathlib import Path

from app.mcp_server.data import INCIDENTS

FM = "---\ndoc_id: {doc_id}\ntitle: {title}\ndepartment: {dept}\ndocument_type: {dtype}\naccess_level: {access}\ncreated_date: {date}\n---\n"

# (doc_id, title, department, document_type, access_level, created_date, body)
STATIC = [
    ("RB-001", "Payment Gateway Timeout Runbook", "payments", "runbook", "internal", "2025-04-02",
     "## Detection\nAlert `gateway_p99_latency > 2s` or card decline rate above 4% for 5 minutes.\n\n## Triage\n1. Check the external card network status page.\n2. Verify circuit breaker state on payment-gateway.\n3. If the external network is degraded, shift traffic to the secondary acquirer route.\n\n## Escalation\nPage the payments on-call, then the incident commander for SEV1."),
    ("RB-002", "Database Connection Pool Exhaustion Runbook", "platform", "runbook", "internal", "2025-03-05",
     "## Symptoms\nAuthorisation timeouts, `pool_in_use == pool_max`, queued requests growing.\n\n## Actions\n1. Identify and kill long-running queries.\n2. Recycle the application pool one pod at a time.\n3. Temporarily reduce retry rate; enable jitter.\n\n## Prevention\nAlert at 80% pool saturation; size pools with 30% headroom."),
    ("RB-003", "TLS Certificate Renewal Runbook", "platform", "runbook", "internal", "2025-03-30",
     "## Scope\nAll mutual-TLS certificates to schemes, acquirers and internal services.\n\n## Procedure\n1. Request the certificate 30 days before expiry.\n2. Deploy to staging, run handshake tests.\n3. Rotate in production during a low-traffic window.\n\n## Monitoring\nExpiry alerts at 30, 14 and 7 days to the team distribution list."),
    ("RB-004", "Kafka Consumer Lag Runbook", "platform", "runbook", "internal", "2025-08-21",
     "## Symptoms\nPayment status events delayed, `consumer_lag > 60s`.\n\n## Actions\n1. Check for rebalance loops in consumer group logs.\n2. Restart consumers with static membership.\n3. Scale partitions only with cooperative rebalancing enabled."),
    ("RB-005", "Safe Rollback and Config Change Runbook", "platform", "runbook", "internal", "2025-06-16",
     "## Rule\nEvery production configuration change requires a canary stage and schema validation.\n\n## Rollback\n1. Identify last known good release.\n2. Run `rollback --service <name> --to <version>`.\n3. Verify health checks and traffic split."),
    ("RB-006", "Fraud Alert Triage Runbook", "security", "runbook", "confidential", "2025-10-10",
     "## Purpose\nTriage of high-risk fraud alerts. Contains thresholds and decision rules.\n\n## Steps\n1. Review the alert score and customer history.\n2. Apply step-up authentication for scores above the review threshold.\n3. Escalate suspected mule accounts to the Financial Crime Unit."),
    ("ARCH-001", "Payments Platform Architecture", "payments", "architecture", "internal", "2025-01-20",
     "## Overview\nThe payments platform comprises payment-gateway, card-switch and the core ledger. Requests flow API gateway -> payment-gateway -> card-switch -> external scheme.\n\n## Resilience\nPayment-gateway is stateless behind a load balancer and uses a PostgreSQL cluster with a connection pool per pod. Status events are published to Kafka."),
    ("ARCH-002", "Event Streaming Architecture", "platform", "architecture", "internal", "2025-02-14",
     "## Kafka\nThree-broker clusters per region, topics partitioned by account id. Consumer groups use cooperative rebalancing.\n\n## Delivery guarantees\nAt-least-once with idempotent consumers; dead-letter topics per consumer group."),
    ("ARCH-003", "API Gateway and Authentication", "security", "architecture", "internal", "2025-03-10",
     "## Authentication\nOAuth2/OIDC with short-lived JWT access tokens signed by auth-service.\n\n## Authorisation\nScopes enforced at the gateway; sensitive routes require step-up authentication."),
    ("ARCH-004", "Disaster Recovery Architecture", "platform", "architecture", "internal", "2025-04-18",
     "## Targets\nTier-1 services: RTO 30 minutes, RPO 5 minutes.\n\n## Approach\nActive-passive across two regions with asynchronous database replication and quarterly failover tests."),
    ("ARCH-005", "Fraud Engine Design", "security", "architecture", "restricted", "2025-09-01",
     "## Restricted\nModel features, score thresholds and rule weights of the fraud engine. Access limited to administrators."),
    ("SPEC-001", "Instant Transfer Product Specification", "payments", "product_spec", "internal", "2025-05-12",
     "## Scope\nReal-time account-to-account transfers up to LKR 500,000, available 24x7.\n\n## Requirements\nConfirmation within 5 seconds; idempotency keys; failed transfers auto-reversed within 60 seconds."),
    ("SPEC-002", "Card Controls Product Specification", "retail", "product_spec", "internal", "2025-07-07",
     "## Scope\nCustomers can freeze/unfreeze cards, set per-channel limits and receive instant alerts.\n\n## Requirements\nControl changes effective within 10 seconds; every change audited."),
    ("SPEC-003", "Merchant QR Payments Specification", "payments", "product_spec", "internal", "2025-08-01",
     "## Scope\nDynamic QR codes for merchants with settlement T+1.\n\n## Requirements\nQR expiry 5 minutes; refunds supported up to 30 days."),
    ("SPEC-004", "Open Banking API Specification", "retail", "product_spec", "public", "2025-09-15",
     "## Scope\nRead-only account information and payment initiation APIs for licensed third parties.\n\n## Requirements\nConsent-based access, OAuth2 scopes, rate limit 100 requests per minute per partner."),
    ("POL-001", "Incident Management Policy", "compliance", "policy", "internal", "2025-01-05",
     "## Severity\nSEV1: customer-facing payment outage. SEV2: degraded service. SEV3: minor impact.\n\n## Requirements\nSEV1 incidents require an incident commander, status updates every 30 minutes and a post-incident review within 5 business days."),
    ("POL-002", "Access Control Policy", "security", "policy", "internal", "2025-01-08",
     "## Principles\nLeast privilege, need-to-know and quarterly access recertification.\n\n## Tools\nAdministrative and write-capable tools require explicit approval from a second authorised person."),
    ("POL-003", "Data Classification Policy", "compliance", "policy", "public", "2025-01-10",
     "## Levels\nPublic, Internal, Confidential, Restricted. Customer data is Confidential by default.\n\n## Handling\nRestricted documents may only be shared with named administrators."),
    ("POL-004", "Change Management Policy", "compliance", "policy", "internal", "2025-02-02",
     "## Standard changes\nPre-approved, low risk, automated.\n\n## Normal changes\nPeer review, canary deployment and rollback plan are mandatory for Tier-1 services."),
    ("MTG-001", "Payments Reliability Review - Q3 2025", "payments", "meeting_notes", "internal", "2025-10-02",
     "## Discussion\nThree SEV1/SEV2 incidents in the quarter. Connection pool sizing and external gateway resilience identified as top themes.\n\n## Actions\nOwner Tharindu Gamage: pool saturation alerts. Owner Nimali Perera: circuit breaker design."),
    ("MTG-002", "Post-Incident Review Notes - INC-2026-004", "payments", "meeting_notes", "internal", "2026-01-23",
     "## Discussion\nThird connection pool exhaustion in twelve months. Agreement that retry storms are the amplifier.\n\n## Decisions\nImplement retry budgets and jitter across payment-gateway clients."),
    ("MTG-003", "Architecture Review Board - January 2026", "platform", "meeting_notes", "internal", "2026-01-30",
     "## Decisions\nApprove cooperative rebalancing for all Kafka consumers. Defer multi-region active-active to H2."),
    ("MTG-004", "Executive Fraud Briefing", "security", "meeting_notes", "restricted", "2026-05-28",
     "## Restricted\nBriefing on fraud losses, investigations and regulator engagement. Administrators only."),
]


def _incident_body(i: dict) -> str:
    return (
        f"## Summary\n{i['title']}. Severity {i['severity']} incident on {i['date']} affecting {i['service']}.\n\n"
        f"## Impact\nDuration {i['duration_min']} minutes. Approximately {i['impact_failed_transactions']} failed transactions.\n\n"
        f"## Root Cause\nCategory: {i['root_cause_category'].replace('_', ' ')}. {i['root_cause']}\n\n"
        f"## Resolution\n{i['resolution']}\n\n"
        f"## Follow-up Actions\n{i['followup']}\n"
    )


def generate(data_dir: str = "data") -> int:
    root = Path(data_dir) / "docs"
    docs = list(STATIC) + [
        (i["id"], f"Incident Report {i['id']}: {i['title']}", i["department"], "incident",
         i["access_level"], i["date"], _incident_body(i)) for i in INCIDENTS
    ]
    for (doc_id, title, dept, dtype, access, date, body) in docs:
        path = root / dept / f"{doc_id}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(FM.format(doc_id=doc_id, title=title, dept=dept, dtype=dtype, access=access, date=date) + "\n" + body,
                        encoding="utf-8")
    return len(docs)


if __name__ == "__main__":
    n = generate(sys.argv[1] if len(sys.argv) > 1 else "data")
    print(f"generated {n} documents")
