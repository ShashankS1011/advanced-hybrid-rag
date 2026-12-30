# Incident Postmortem: INC-2026-0214 (EU Control Plane Auth & Kafka Lag)

**Date:** 2026-02-14
**Severity:** SEV-1
**Mean Time to Resolution (MTTR):** 47 minutes
**Owner:** Platform Reliability Engineering

## Summary

At `14:08 UTC`, an expired intermediate TLS leaf certificate rotated out of step with Kafka consumer group rebalancing in `eu-central-1`. Coupled with transient Raft heartbeat timeouts (`ERR_RAFT_QUORUM_409`), ingestion job queues backed up by 142,000 messages for 47 minutes.

## Exact Timeline (UTC)

- **14:08 UTC** — Alert `kafka_consumer_lag_gt_50k` fired on `ingest-workers-eu`.
- **14:15 UTC** — Primary shard emitted `ERR_RAFT_QUORUM_409` across zone `eu-central-1b`.
- **14:27 UTC** — Disabled canary flag `adaptive_rerank_v2` temporarily to halve per-chunk CPU load during backlog catch-up.
- **14:55 UTC** — Re-issued intermediate cert via `vault-pki` and cleared consumer lag below threshold (`< 500` messages).

## Diagnostic Commands Run

```bash
kubectl -n nebula-prod exec deploy/kafka-admin -- kafka-consumer-groups.sh --describe --group rag-ingestors
openssl s_client -connect ingest.eu-central-1.internal:9093 -showcerts
```

## Remediation Action Items

1. Enforce dual-slot KMS + TLS cert overlap of 72 hours prior to leaf expiry.
2. Add automated circuit breaker `zero_key_fallback` when upstream LLM providers return sustained `429`.
