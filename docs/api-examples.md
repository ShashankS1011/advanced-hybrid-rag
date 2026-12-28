# FastAPI Client Integration Examples

This guide provides copy-pasteable Python and JavaScript snippets for calling the `Advanced Production Hybrid RAG Engine` REST and Server-Sent Events (SSE) endpoints served by `src/api.py`.

Start the local server:
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

If `API_AUTH_TOKEN` is configured in `.env`, pass either `Authorization: Bearer <token>` or `X-API-Key: <token>` on `/upload`, `/query`, `/stream`, `/documents`, `/cache/clear`, and `/metrics`. Every response also includes `X-Request-ID` and `X-Process-Time-Ms` headers for traceability.

---

## Python Client (`httpx`)

### 1. Upload, Query, Telemetry, and Cleanup

```python
import httpx

BASE_URL = "http://localhost:8000"
HEADERS = {}  # Optional: {"Authorization": "Bearer $HYBRID_RAG_API_KEY"}

with httpx.Client(base_url=BASE_URL, headers=HEADERS, timeout=60.0) as client:
    # 1. Health check
    health = client.get("/health").json()
    print("Supported formats:", health["supported_formats"])

    # 2. Upload any supported file (.pdf, .txt, .md, .csv, .tsv, .docx, .xlsx)
    with open("data/financial_report.pdf", "rb") as f:
        doc = client.post("/upload", files={"file": ("financial_report.pdf", f, "application/pdf")}).json()
    doc_id = doc["doc_id"]
    print(f"Indexed doc_id={doc_id} ({doc['chunks']} chunks)")

    # 3. Query synchronously
    res = client.post(
        "/query",
        json={
            "question": "What was the total revenue recorded by Acme Corporation in Q4 2025?",
            "doc_id": doc_id,
            "chat_history": [],
        },
    ).json()
    print("Answer:", res["answer"])
    print("Citation Verification:", res["citation_verification"])
    print("Sources:", [(s["file"], s["page"], s["score"]) for s in res["sources"]])

    # 4. Inspect runtime metrics and clear cache if needed
    print("Metrics:", client.get("/metrics").json())
    print("Cache cleared:", client.post("/cache/clear").json())

    # 5. Evict document pipeline from memory and disk persistence
    print("Evicted:", client.delete(f"/documents/{doc_id}").json())
```

### 2. Multi-Document Workspace Creation & Query

```python
import httpx

with httpx.Client(base_url="http://localhost:8000", timeout=60.0) as client:
    ws = client.post(
        "/documents/workspace",
        json={"document_paths": ["financial_report.pdf", "Research_paper_2 (1).pdf"]},
    ).json()
    print(f"Created workspace {ws['doc_id']} with files:", ws["files"])

    res = client.post(
        "/query",
        json={
            "question": "Compare the key findings across all active reports.",
            "doc_id": ws["doc_id"],
            "chat_history": [],
        },
    ).json()
    print(res["answer"])
```

### 3. Streaming Responses via SSE (`/stream`)

The `/stream` endpoint emits token deltas (`{"token": "..."}`), followed by a final citation frame (`{"sources": [...], "doc_id": "...", "cached": false, "retrieval_meta": {...}, "citation_verification": {...}}`) and `[DONE]`.

```python
import json
import httpx

payload = {
    "question": "Summarize the operational risks for FY2026.",
    "document_path": "financial_report.pdf",
    "chat_history": [],
}

with httpx.Client(base_url="http://localhost:8000", timeout=60.0) as client:
    with client.stream("POST", "/stream", json=payload) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            event = json.loads(raw)
            if "token" in event:
                print(event["token"], end="", flush=True)
            elif "sources" in event:
                print("\n\nSources:", event["sources"])
            elif "error" in event:
                print("\nError:", event["error"])
```

---

### 4. PDF Page Preview and Job Deletion

Render one page of an indexed PDF as a PNG image:

```bash
curl -H "Authorization: Bearer $HYBRID_RAG_API_KEY" "http://localhost:8000/documents/DOC_ID/pages/1/preview?dpi=150" -o page-1.png
```

`page` is 1-based. `dpi` defaults to `150` and must be between `72` and `300`. A successful response has status `200`, content type `image/png`, and the PNG bytes as the body. The endpoint returns `400` if the document is not a PDF, `404` if the document or page does not exist, and `503` if PyMuPDF is not installed.

Delete a background job record:

```bash
curl -X DELETE -H "Authorization: Bearer $HYBRID_RAG_API_KEY" http://localhost:8000/jobs/JOB_ID
```

A successful response returns JSON with `status` set to `deleted` and the `job_id`.

### 5. Python SDK (`HybridRAGClient`)

The typed client in `hybrid_rag/client.py` wraps the HTTP API and raises `HybridRAGClientError` for API errors.

```python
import os

from hybrid_rag.client import HybridRAGClient

with HybridRAGClient("http://localhost:8000", api_token=os.environ["HYBRID_RAG_API_KEY"]) as client:
    print(client.health())
    doc = client.upload("data/financial_report.pdf")
    answer = client.query("What was total revenue?", doc_id=doc.doc_id)
    print(answer.answer)
    preview_png = client.get_page_preview(doc.doc_id, page=1, dpi=150)
    jobs = client.list_jobs(limit=10)
    client.delete_job(jobs[0].job_id)
```

`HybridRAGClient(base_url, api_token=None, timeout_seconds=60.0, client=None)` sends the token as a Bearer token when one is given. Its methods are `health`, `get_page_preview`, `upload`, `query`, `stream`, `compare`, `delete_document`, `list_jobs`, `get_job`, `delete_job`, and `close`. Use it as a context manager or call `close()` when finished.

For async code, `AsyncHybridRAGClient` has the same constructor and provides `health`, `get_page_preview`, `query`, `stream`, `list_jobs`, `get_job`, `delete_job`, and `aclose`. It does not provide `upload`, `compare`, or `delete_document`.

---

## JavaScript Client / TypeScript (`fetch` SSE Reader)

```javascript
async function streamRagQuery(question, documentPath, apiToken = "") {
  const headers = { "Content-Type": "application/json" };
  if (apiToken) {
    headers["Authorization"] = `Bearer ${apiToken}`;
  }

  const response = await fetch("http://localhost:8000/stream", {
    method: "POST",
    headers,
    body: JSON.stringify({
      question,
      document_path: documentPath,
      chat_history: [],
    }),
  });

  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const payload = line.slice(6).trim();
      if (payload === "[DONE]") return;
      const event = JSON.parse(payload);
      if (event.token) {
        process.stdout.write(event.token);
      } else if (event.sources) {
        console.log("\nCitations:", event.sources);
      }
    }
  }
}
```
