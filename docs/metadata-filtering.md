# Metadata Filtering Query Example

Use metadata filtering to restrict retrieval to specific documents inside a multi-document workspace without re-indexing.

## Scenario

Suppose you index a workspace containing both `cloud_architecture_handbook.pdf` and `incident_postmortem_2026_02.md`, and you want to answer a question using **only** `incident_postmortem_2026_02.md`.

## Complete Request

First create the multi-document workspace via `POST /documents/workspace`, then pass `source_files` to `POST /query`:

```python
import httpx

BASE_URL = "http://localhost:8000"

with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
    # 1. Index a multi-document workspace
    workspace = client.post(
        "/documents/workspace",
        json={
            "document_paths": [
                "cloud_architecture_handbook.pdf",
                "incident_postmortem_2026_02.md",
            ]
        },
    ).json()

    # 2. Query with metadata filtering applied via source_files
    response = client.post(
        "/query",
        json={
            "question": "What caused the EU control plane incident and what was the MTTR?",
            "doc_id": workspace["doc_id"],
            "source_files": ["incident_postmortem_2026_02.md"],
            "retrieval_only": False,
            "chat_history": [],
        },
    )
    response.raise_for_status()
    print(response.json())
```

You can also skip the separate `/documents/workspace` call and pass `"document_paths": ["cloud_architecture_handbook.pdf", "incident_postmortem_2026_02.md"]` directly in the `/query` payload alongside `"source_files"`.

### Filter Fields Explained

- `doc_id`: Selects the indexed single-document or multi-document workspace to search against.
- `document_paths`: Specifies an inline list of filenames inside `data/` to load as a workspace when `doc_id` is not provided.
- `source_files`: Restricts retrieved chunks to the named source filenames (matched case-insensitively by basename) or chunk `doc_id` values within the active workspace.

## Response Shape

```json
{
  "question": "What caused the EU control plane incident and what was the MTTR?",
  "answer": "An expired intermediate TLS leaf certificate rotated out of step with Kafka consumer group rebalancing in eu-central-1, and the MTTR was 47 minutes [1].",
  "sources": [
    {
      "file": "data/incident_postmortem_2026_02.md",
      "page": 1,
      "score": 0.94,
      "text": "At 14:08 UTC, an expired intermediate TLS leaf certificate rotated out of step with Kafka consumer group rebalancing in eu-central-1..."
    }
  ],
  "doc_id": "ws_abc123",
  "cached": false,
  "mode": "rag",
  "retrieval_meta": {
    "search_query": "What caused the EU control plane incident and what was the MTTR?",
    "doc_filter": ["incident_postmortem_2026_02.md"]
  },
  "citation_verification": {
    "verified": true
  }
}
```

Filtered results appear in the `sources` array, where every `file` entry matches the filter in `source_files`, and `retrieval_meta.doc_filter` records the active filter list. Scoped queries bypass the semantic query cache (`"cached": false`).

## When No Document Matches the Filter

If no retrieved chunk matches `source_files` (for example, `source_files` names a file not present in the workspace), the API still returns HTTP `200` with an empty `sources` list and `"mode": "empty"`:

```json
{
  "question": "What caused the EU control plane incident and what was the MTTR?",
  "answer": "I couldn't find relevant information in the supplied document.",
  "sources": [],
  "doc_id": "ws_abc123",
  "cached": false,
  "mode": "empty",
  "retrieval_meta": {
    "doc_filter": ["nonexistent_file.pdf"]
  },
  "citation_verification": {}
}
```
