"""Practical building blocks for thirty retrieval improvements.

Each public helper is small, dependency free and usable on its own.
Callers can adopt one piece at a time without changing the pipeline.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

IMPROVEMENTS = (
    "adaptive fusion",
    "late interaction",
    "time and version retrieval",
    "live sync and deletion",
    "tables and figures",
    "canonical duplicates",
    "claim citation repair",
    "contradictions",
    "structured answers",
    "evidence comparison",
    "collections and shared views",
    "conversation branching",
    "OpenAI compatible endpoint",
    "webhooks",
    "batch cost preview",
    "chunk access control",
    "sensitive data quarantine",
    "audit trail",
    "paraphrase tests",
    "scale and load tests",
    "provider drills",
    "zero downtime index switch",
    "Helm and cloud deployment",
    "air gapped bundle",
    "migration guides",
    "domain cookbooks",
    "architecture records",
    "plugin registry",
    "benchmark leaderboard",
    "contributor ladder and mentorship",
)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _overlap(left: str, right: str) -> float:
    a, b = set(_tokens(left)), set(_tokens(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# 1. Adaptive fusion
def adaptive_fusion(
    rankings: dict[str, list[Any]],
    weights: dict[str, float] | None = None,
    feedback: dict[str, float] | None = None,
    k: int = 60,
) -> list[tuple[Any, float]]:
    """Fuse ranked id lists with reciprocal rank fusion.

    Feedback maps a ranker name to a success rate between zero and one.
    A ranker that has served readers well earns more weight over time.
    """
    weights = weights or {}
    feedback = feedback or {}
    scores: Counter = Counter()
    for name, ids in rankings.items():
        rate = min(1.0, max(0.0, float(feedback.get(name, 0.5))))
        weight = float(weights.get(name, 1.0)) * (0.5 + rate)
        for rank, item_id in enumerate(ids, start=1):
            scores[item_id] += weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], str(pair[0])))


# 2. Late interaction
def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norm = math.sqrt(sum(a * a for a in left))
    norm *= math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


def late_interaction_score(query_vectors: list[list[float]], document_vectors: list[list[float]]) -> float:
    """Score with MaxSim, the heart of late interaction retrieval."""
    if not query_vectors or not document_vectors:
        return 0.0
    total = 0.0
    for query in query_vectors:
        total += max(_cosine(query, doc) for doc in document_vectors)
    return total / len(query_vectors)


def rank_late_interaction(
    query_vectors: list[list[float]],
    documents: dict[Any, list[list[float]]],
) -> list[tuple[Any, float]]:
    scored = [(doc_id, late_interaction_score(query_vectors, vectors)) for doc_id, vectors in documents.items()]
    return sorted(scored, key=lambda pair: (-pair[1], str(pair[0])))


# 3. Time and version aware retrieval
def filter_by_time_and_version(
    items: list[dict[str, Any]],
    as_of: str | None = None,
    version: str | None = None,
) -> list[dict[str, Any]]:
    """Keep items valid at a moment, optionally pinned to a version.

    Dates compare as ISO strings, so callers pass values such as
    2026-12-26 or full timestamps in one consistent format.
    """
    kept = []
    for item in items:
        if version is not None and item.get("version") != version:
            continue
        if as_of is not None:
            start = item.get("valid_from")
            end = item.get("valid_to")
            if start and as_of < start:
                continue
            if end and as_of >= end:
                continue
        kept.append(item)
    return kept


def latest_version(items: list[dict[str, Any]], key: str = "document_id") -> list[dict[str, Any]]:
    best = {}
    for item in items:
        current = best.get(item[key])
        stamp = (str(item.get("valid_from", "")), str(item.get("version", "")))
        if current is None or stamp > current[0]:
            best[item[key]] = (stamp, item)
    return [pair[1] for pair in best.values()]


# 4. Live sync and deletion
def plan_live_sync(current: dict[Any, str], incoming: dict[Any, str]) -> dict[str, list[Any]]:
    """Diff two id to hash maps into a sync plan."""
    current_ids, incoming_ids = set(current), set(incoming)
    shared = current_ids & incoming_ids
    return {
        "added": sorted(incoming_ids - current_ids),
        "updated": sorted(i for i in shared if current[i] != incoming[i]),
        "deleted": sorted(current_ids - incoming_ids),
        "unchanged": sorted(i for i in shared if current[i] == incoming[i]),
    }


def apply_deletions(chunks: list[dict[str, Any]], deleted_ids: list[Any]) -> list[dict[str, Any]]:
    """Drop chunks whose document was deleted at the source."""
    deleted = set(deleted_ids)
    return [c for c in chunks if c.get("document_id") not in deleted]


# 5. Tables and figures
def extract_tables_and_figures(text: str) -> dict[str, Any]:
    """Pull markdown tables and figure references out of a document."""
    tables, rows = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if all(set(cell) <= set("-: ") for cell in cells):
                continue
            rows.append(cells)
        elif rows:
            tables.append(rows)
            rows = []
    if rows:
        tables.append(rows)
    found = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", text)
    figures = [{"alt": alt, "source": source} for alt, source in found]
    captions = re.findall(r"(?im)^\s*(figure\s+\d+[^\n]*)$", text)
    return {"tables": tables, "figures": figures, "captions": captions}


def table_to_text(table: list[list[str]]) -> str:
    """Flatten a table into sentences a retriever can match."""
    if not table:
        return ""
    header = table[0]
    lines = []
    for row in table[1:]:
        pairs = zip(header, row, strict=False)
        lines.append("; ".join(f"{name} is {value}" for name, value in pairs))
    return ". ".join(lines)


# 6. Canonical duplicates
def canonical_duplicates(documents: list[dict[str, Any]], threshold: float = 0.9) -> dict[str, Any]:
    """Group exact and near duplicates behind one canonical copy."""
    groups, canonical = [], {}
    for doc in documents:
        text = " ".join(_tokens(doc.get("text", "")))
        placed = False
        for group in groups:
            first = group[0]
            same = _digest(text) == _digest(first["_normalised"])
            near = _overlap(text, first["_normalised"]) >= threshold
            if same or near:
                group.append({**doc, "_normalised": text})
                canonical[doc["id"]] = first["id"]
                placed = True
                break
        if not placed:
            groups.append([{**doc, "_normalised": text}])
            canonical[doc["id"]] = doc["id"]
    clean = []
    for group in groups:
        clean.append([{k: v for k, v in doc.items() if k != "_normalised"} for doc in group])
    return {"groups": clean, "canonical": canonical}


# 7. Claim level citation repair
def repair_claim_citations(
    claims: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    minimum: float = 0.2,
) -> list[dict[str, Any]]:
    """Attach the best supporting source to claims that lack one."""
    by_id = {source["id"]: source for source in sources}
    repaired = []
    for claim in claims:
        citations = [c for c in claim.get("citations", []) if c in by_id]
        best_id, best_score = None, 0.0
        for source in sources:
            score = _overlap(claim["text"], source.get("text", ""))
            if score > best_score:
                best_id, best_score = source["id"], score
        supported = best_score >= minimum
        if not citations and supported:
            citations = [best_id]
        repaired.append(
            {
                **claim,
                "citations": citations,
                "supported": bool(citations) and supported,
                "support_score": round(best_score, 4),
            },
        )
    return repaired


# 8. Contradiction detection
def find_contradictions(statements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag statements about one subject that carry different values."""
    grouped = defaultdict(list)
    for statement in statements:
        grouped[statement["subject"].lower()].append(statement)
    conflicts = []
    for subject, group in grouped.items():
        values = {str(item["value"]).lower() for item in group}
        if len(values) > 1:
            conflicts.append({"subject": subject, "statements": group})
    return conflicts


def has_negation_conflict(left: str, right: str) -> bool:
    negations = {"not", "no", "never", "none", "cannot"}
    left_tokens, right_tokens = set(_tokens(left)), set(_tokens(right))
    shared = len(left_tokens & right_tokens) >= 3
    differs = bool(left_tokens & negations) != bool(right_tokens & negations)
    return shared and differs


# 9. Structured answers
def structured_answer(
    summary: str,
    evidence: list[dict[str, Any]],
    caveats: list[str] | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Build an answer payload with a stable shape for clients."""
    if not summary.strip():
        raise ValueError("summary must not be empty")
    if confidence is not None and not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must sit between zero and one")
    items = [{"source_id": item["source_id"], "quote": item.get("quote", "")} for item in evidence]
    return {
        "summary": summary.strip(),
        "evidence": items,
        "caveats": list(caveats or []),
        "confidence": confidence,
    }


def validate_structured_answer(payload: dict[str, Any]) -> list[str]:
    problems = []
    if not str(payload.get("summary", "")).strip():
        problems.append("missing summary")
    for item in payload.get("evidence", []):
        if not item.get("source_id"):
            problems.append("evidence without a source id")
    return problems


# 10. Evidence comparison
def compare_evidence(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare two evidence sets by source id and wording."""
    left_ids = {item["source_id"] for item in left}
    right_ids = {item["source_id"] for item in right}
    union = left_ids | right_ids
    agreement = len(left_ids & right_ids) / len(union) if union else 1.0
    return {
        "shared": sorted(left_ids & right_ids),
        "only_left": sorted(left_ids - right_ids),
        "only_right": sorted(right_ids - left_ids),
        "agreement": round(agreement, 4),
    }


# 11. Collections and shared views
@dataclass
class SharedView:
    collection_id: str
    permission: str = "view"
    expires_at: float | None = None
    token_hash: str = ""

    @classmethod
    def create(
        cls,
        collection_id: str,
        token: str,
        permission: str = "view",
        ttl_seconds: float | None = None,
    ) -> SharedView:
        if permission not in {"view", "comment", "edit"}:
            raise ValueError("unknown permission")
        expiry = time.time() + ttl_seconds if ttl_seconds else None
        return cls(collection_id, permission, expiry, _digest(token))

    def allows(self, token: str, permission: str = "view") -> bool:
        order = {"view": 1, "comment": 2, "edit": 3}
        if self.expires_at is not None and time.time() > self.expires_at:
            return False
        if order[permission] > order[self.permission]:
            return False
        return hmac.compare_digest(self.token_hash, _digest(token))


def collection_view(documents: list[dict[str, Any]], collection_id: str, query: str = "") -> list[dict[str, Any]]:
    """Filter a collection and rank it for one shared view."""
    members = [d for d in documents if d.get("collection_id") == collection_id]
    if query:
        members.sort(key=lambda d: -_overlap(query, d.get("text", "")))
    return members


# 12. Conversation branching
@dataclass
class ConversationTree:
    nodes: dict = field(default_factory=dict)
    counter: int = 0

    def add(self, message: str, parent_id: str | None = None) -> str:
        if parent_id is not None and parent_id not in self.nodes:
            raise KeyError(parent_id)
        self.counter += 1
        node_id = f"n{self.counter}"
        self.nodes[node_id] = {"message": message, "parent": parent_id}
        return node_id

    def branch(self, node_id: str, message: str) -> str:
        """Start a new line of conversation from an earlier turn."""
        return self.add(message, parent_id=node_id)

    def path(self, node_id: str) -> list[str]:
        messages = []
        while node_id is not None:
            node = self.nodes[node_id]
            messages.append(node["message"])
            node_id = node["parent"]
        return list(reversed(messages))


# 13. OpenAI compatible endpoint payloads
def handle_openai_chat_request(payload: dict[str, Any], answer_fn: Any) -> dict[str, Any]:
    """Serve one chat completions style request through answer_fn.

    The transport stays with the web framework. This helper owns the
    request checks and the response shape clients already understand.
    """
    messages = payload.get("messages") or []
    user_turns = [m for m in messages if m.get("role") == "user"]
    if not user_turns:
        raise ValueError("at least one user message is required")
    question = str(user_turns[-1].get("content", "")).strip()
    if not question:
        raise ValueError("the user message must not be empty")
    result = answer_fn(question)
    answer = result["answer"] if isinstance(result, dict) else str(result)
    citations = result.get("citations", []) if isinstance(result, dict) else []
    return {
        "id": "chatcmpl-" + _digest(question + answer)[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model", "hybrid-rag"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            },
        ],
        "citations": citations,
        "usage": {
            "prompt_tokens": len(_tokens(question)),
            "completion_tokens": len(_tokens(answer)),
        },
    }


# 14. Webhooks
@dataclass
class WebhookRegistry:
    hooks: list = field(default_factory=list)

    def register(self, url: str, events: list[str], secret: str) -> dict[str, Any]:
        if not url.startswith("https://"):
            raise ValueError("webhook urls must use https")
        hook = {"url": url, "events": list(events), "secret": secret}
        self.hooks.append(hook)
        return hook

    def deliveries(self, event: str, payload: Any) -> list[dict[str, Any]]:
        """Build signed deliveries. Sending stays with the caller."""
        body = json.dumps({"event": event, "data": payload}, sort_keys=True)
        ready = []
        for hook in self.hooks:
            if event not in hook["events"] and "*" not in hook["events"]:
                continue
            key = hook["secret"].encode()
            signature = hmac.new(key, body.encode(), hashlib.sha256).hexdigest()
            ready.append(
                {
                    "url": hook["url"],
                    "body": body,
                    "headers": {"X-Signature": f"sha256={signature}"},
                    "retry_delays_seconds": [5, 30, 120, 600],
                },
            )
        return ready


def verify_webhook(secret: str, body: str, signature: str) -> bool:
    expected = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(f"sha256={expected}", signature)


# 15. Batch cost preview
def estimate_batch_cost(
    items: list[Any],
    price_per_thousand: float = 0.0,
    budget: float | None = None,
) -> dict[str, Any]:
    """Preview token volume and spend before a batch job starts."""
    per_item = []
    for item in items:
        text = item if isinstance(item, str) else item.get("text", "")
        tokens = max(1, math.ceil(len(text) / 4)) if text else 0
        per_item.append(tokens)
    total_tokens = sum(per_item)
    total_cost = total_tokens / 1000 * price_per_thousand
    return {
        "items": len(per_item),
        "tokens": total_tokens,
        "estimated_cost": round(total_cost, 6),
        "within_budget": budget is None or total_cost <= budget,
        "largest_item_tokens": max(per_item, default=0),
    }


# 16. Chunk level access control
def filter_chunks_by_access(
    chunks: list[dict[str, Any]],
    user_id: str | None = None,
    roles: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Keep only chunks the reader may see.

    A chunk with no access block is public. Otherwise the reader needs
    to own it, hold a listed role, or match a listed user id.
    """
    roles = set(roles or [])
    kept = []
    for chunk in chunks:
        access = chunk.get("access") or {}
        if access.get("public", not access):
            kept.append(chunk)
        elif user_id and user_id in access.get("users", []):
            kept.append(chunk)
        elif user_id and user_id == access.get("owner"):
            kept.append(chunk)
        elif roles & set(access.get("roles", [])):
            kept.append(chunk)
    return kept


# 17. Sensitive data quarantine
_SENSITIVE = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+", re.I),
    "card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "secret": re.compile(r"(?i)\b(api[_-]?key|password|token)\s*[:=]\s*\S+"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}


def quarantine_sensitive(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Hold back chunks that look sensitive, with the reason named."""
    clean, held = [], []
    for chunk in chunks:
        text = chunk.get("text", "")
        reasons = [name for name, pat in _SENSITIVE.items() if pat.search(text)]
        if reasons:
            held.append({**chunk, "quarantine_reasons": reasons})
        else:
            clean.append(chunk)
    return {"clean": clean, "quarantined": held}


def redact_sensitive(text: str) -> str:
    for pattern in _SENSITIVE.values():
        text = pattern.sub("[redacted]", text)
    return text


# 18. Audit trail
@dataclass
class AuditTrail:
    entries: list = field(default_factory=list)

    def record(self, actor: str, action: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
        previous = self.entries[-1]["hash"] if self.entries else "genesis"
        entry = {
            "actor": actor,
            "action": action,
            "detail": detail or {},
            "at": int(time.time()),
            "previous": previous,
        }
        entry["hash"] = _digest(json.dumps(entry, sort_keys=True))
        self.entries.append(entry)
        return entry

    def verify(self) -> bool:
        previous = "genesis"
        for entry in self.entries:
            if entry["previous"] != previous:
                return False
            body = {k: v for k, v in entry.items() if k != "hash"}
            if _digest(json.dumps(body, sort_keys=True)) != entry["hash"]:
                return False
            previous = entry["hash"]
        return True


# 19. Paraphrase robustness tests
_SYNONYMS = {
    "how": "in what way",
    "what": "which thing",
    "why": "for what reason",
    "show": "display",
    "find": "locate",
    "list": "name",
    "explain": "describe",
    "cost": "price",
}


def paraphrase_variants(query: str) -> list[str]:
    variants = [query]
    lowered = query.lower()
    for word, replacement in _SYNONYMS.items():
        if re.search(rf"\b{word}\b", lowered):
            variants.append(re.sub(rf"\b{word}\b", replacement, lowered))
    variants.append("please answer this. " + query)
    return list(dict.fromkeys(variants))


def paraphrase_consistency(answers: list[str]) -> float:
    """Mean wording overlap across answers to reworded questions."""
    if len(answers) < 2:
        return 1.0
    scores = [_overlap(answers[0], other) for other in answers[1:]]
    return round(sum(scores) / len(scores), 4)


# 20. Scale and load tests
def percentile(values: list[float], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(percent / 100 * len(ordered)) - 1)
    return ordered[max(0, index)]


def run_load_probe(call: Any, requests: list[Any]) -> dict[str, Any]:
    """Time a callable across requests and summarise the spread."""
    timings, failures = [], 0
    started = time.perf_counter()
    for request in requests:
        begin = time.perf_counter()
        try:
            call(request)
        except Exception:
            failures += 1
        timings.append((time.perf_counter() - begin) * 1000)
    elapsed = time.perf_counter() - started
    throughput = round(len(requests) / elapsed, 3) if elapsed else 0.0
    return {
        "requests": len(requests),
        "failures": failures,
        "p50_ms": round(percentile(timings, 50), 3),
        "p95_ms": round(percentile(timings, 95), 3),
        "throughput_per_second": throughput,
    }


def scale_plan(
    chunks: int,
    dimensions: int = 384,
    bytes_per_value: int = 4,
    shard_chunks: int = 250000,
) -> dict[str, Any]:
    """Estimate vector memory and shard count before scaling up."""
    memory = chunks * dimensions * bytes_per_value
    return {
        "chunks": chunks,
        "vector_memory_mb": round(memory / 1_000_000, 2),
        "shards": max(1, math.ceil(chunks / shard_chunks)),
    }


# 21. Provider outage drills
def provider_drill(providers: list[tuple[str, Any]], down: Any = ()) -> dict[str, Any]:
    """Walk the provider chain with some providers marked down.

    Providers are name and health check pairs. The drill reports the
    first healthy choice and every step it had to skip.
    """
    steps = []
    for name, check in providers:
        if name in down:
            steps.append({"provider": name, "status": "simulated outage"})
            continue
        try:
            healthy = bool(check())
        except Exception:
            healthy = False
        status = "healthy" if healthy else "failing"
        steps.append({"provider": name, "status": status})
        if healthy:
            return {"selected": name, "steps": steps, "recovered": True}
    return {"selected": None, "steps": steps, "recovered": False}


# 22. Zero downtime index switch
@dataclass
class IndexSwitch:
    active: str
    standby: str | None = None
    history: list = field(default_factory=list)

    def stage(self, index_name: str) -> None:
        self.standby = index_name

    def switch(self, validate: Any) -> str:
        """Promote the staged index only after it passes checks."""
        if not self.standby:
            raise ValueError("no staged index to switch to")
        if not validate(self.standby):
            raise ValueError("staged index failed validation")
        previous, self.active = self.active, self.standby
        self.standby = previous
        self.history.append({"from": previous, "to": self.active})
        return self.active

    def rollback(self) -> str:
        if not self.history:
            raise ValueError("nothing to roll back")
        last = self.history.pop()
        self.standby, self.active = self.active, last["from"]
        return self.active


# 23. Helm and cloud deployment values
def helm_values(
    image: str,
    tag: str = "latest",
    replicas: int = 2,
    cpu: str = "500m",
    memory: str = "1Gi",
) -> str:
    """Render the values a Helm chart needs for a small cloud deploy."""
    if replicas < 1:
        raise ValueError("replicas must be at least one")
    lines = [
        "replicaCount: " + str(replicas),
        "image:",
        "  repository: " + image,
        "  tag: " + tag,
        "resources:",
        "  requests:",
        "    cpu: " + cpu,
        "    memory: " + memory,
        "autoscaling:",
        "  enabled: true",
        "  minReplicas: " + str(replicas),
        "  maxReplicas: " + str(replicas * 3),
    ]
    return "\n".join(lines) + "\n"


def cloud_checklist() -> list[str]:
    return [
        "store secrets in the cloud secret manager",
        "run at least two replicas behind the load balancer",
        "send logs and traces to one shared place",
        "back up the index before every switch",
        "alert on error rate and answer latency",
    ]


# 24. Air gapped bundle
def air_gapped_manifest(files: dict[str, str], images: Any = ()) -> dict[str, Any]:
    """Checksum a bundle so an offline site can verify every piece."""
    entries = [
        {
            "name": name,
            "sha256": _digest(content),
            "bytes": len(content),
        }
        for name, content in sorted(files.items())
    ]
    return {
        "files": entries,
        "images": list(images),
        "requires_network": False,
        "manifest_hash": _digest(json.dumps(entries, sort_keys=True)),
    }


def verify_air_gapped_manifest(manifest: dict[str, Any], files: dict[str, str]) -> bool:
    for entry in manifest["files"]:
        content = files.get(entry["name"])
        if content is None or _digest(content) != entry["sha256"]:
            return False
    return True


# 25. Migration guides
def migration_guide(
    from_version: str,
    to_version: str,
    changes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Turn a change list into ordered steps a reader can follow."""
    steps = [f"Back up the index and configuration on {from_version}."]
    breaking = []
    for change in changes:
        if change.get("breaking"):
            breaking.append(change["title"])
        steps.append(change["action"])
    steps.append(f"Run the test suite, then switch traffic to {to_version}.")
    steps.append("Keep the previous index ready for a quick rollback.")
    return {
        "from": from_version,
        "to": to_version,
        "steps": steps,
        "breaking_changes": breaking,
    }


# 26. Domain cookbooks
_COOKBOOKS = {
    "legal": (900, "cite the clause and the document date"),
    "medical": (700, "quote the source and flag uncertainty"),
    "finance": (800, "show the period and the currency with every figure"),
    "support": (500, "answer in steps and link the help article"),
    "engineering": (1000, "name the version and the exact setting"),
}


def domain_cookbook(domain: str) -> dict[str, Any]:
    if domain not in _COOKBOOKS:
        raise ValueError("unknown domain: " + domain)
    chunk_size, guidance = _COOKBOOKS[domain]
    return {
        "domain": domain,
        "chunk_size": chunk_size,
        "answer_guidance": guidance,
        "checks": [
            "every claim carries a citation",
            "stale documents stay out of the answer",
            "a person reviews answers below the confidence bar",
        ],
    }


# 27. Architecture decision records
def architecture_record(number: int, title: str, context: str, decision: str, consequences: str) -> str:
    """Render one decision record in a consistent shape."""
    fields = (
        ("title", title),
        ("context", context),
        ("decision", decision),
        ("consequences", consequences),
    )
    for label, value in fields:
        if not str(value).strip():
            raise ValueError(label + " must not be empty")
    parts = [
        f"# {number}. {title}",
        "",
        "## Status",
        "",
        "Accepted.",
        "",
        "## Context",
        "",
        context,
        "",
        "## Decision",
        "",
        decision,
        "",
        "## Consequences",
        "",
        consequences,
        "",
    ]
    return "\n".join(parts)


# 28. Plugin registry
@dataclass
class PluginRegistry:
    plugins: dict = field(default_factory=dict)

    def register(self, name: str, version: str, hooks: dict[str, Any]) -> dict[str, Any]:
        if name in self.plugins:
            raise ValueError("plugin already registered: " + name)
        plugin = {"version": version, "hooks": dict(hooks), "enabled": True}
        self.plugins[name] = plugin
        return plugin

    def set_enabled(self, name: str, enabled: bool) -> None:
        self.plugins[name]["enabled"] = bool(enabled)

    def run_hook(self, hook: str, value: Any) -> Any:
        """Pass a value through every enabled plugin hook in order."""
        for plugin in self.plugins.values():
            if plugin["enabled"] and hook in plugin["hooks"]:
                value = plugin["hooks"][hook](value)
        return value

    def catalogue(self) -> list[dict[str, Any]]:
        items = sorted(self.plugins.items())
        return [{"name": name, "version": p["version"], "enabled": p["enabled"]} for name, p in items]


# 29. Benchmark leaderboard
def benchmark_leaderboard(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank runs by quality first, then speed, then cost."""
    ranked = []
    for result in results:
        score = float(result["score"])
        latency = float(result.get("latency_ms", 0))
        cost = float(result.get("cost", 0))
        composite = score - latency / 100000 - cost / 100
        ranked.append({**result, "composite": round(composite, 6)})
    ranked.sort(key=lambda item: -item["composite"])
    for place, item in enumerate(ranked, start=1):
        item["rank"] = place
    return ranked


def leaderboard_markdown(results: list[dict[str, Any]]) -> str:
    lines = ["| Rank | System | Score |", "| --- | --- | --- |"]
    for item in benchmark_leaderboard(results):
        lines.append(f"| {item['rank']} | {item['name']} | {item['score']} |")
    return "\n".join(lines) + "\n"


# 30. Contributor ladder and mentorship
_LADDER = [
    (0, "newcomer", "open a first small pull request"),
    (1, "contributor", "review a pull request from someone else"),
    (5, "regular", "own a small feature from issue to release"),
    (15, "maintainer in training", "triage issues for one release cycle"),
    (40, "maintainer", "mentor a newcomer through a first change"),
]


def contributor_ladder(merged_pull_requests: int) -> dict[str, Any]:
    current = _LADDER[0]
    upcoming = None
    for rung in _LADDER:
        if merged_pull_requests >= rung[0]:
            current = rung
        elif upcoming is None:
            upcoming = rung
    return {
        "level": current[1],
        "next_level": upcoming[1] if upcoming else None,
        "next_step": upcoming[2] if upcoming else current[2],
        "merged_pull_requests": merged_pull_requests,
    }


def match_mentor(area: str, mentors: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the mentor with room who knows the requested area."""
    candidates = [m for m in mentors if area in m.get("areas", []) and m.get("capacity", 0) > 0]
    if not candidates:
        return None
    return max(candidates, key=lambda mentor: mentor["capacity"])
