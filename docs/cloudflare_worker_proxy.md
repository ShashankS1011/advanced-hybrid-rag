# Cloudflare Workers AI Free-Tier Proxy + Zero-Key Mode

Avoid requiring visitors to generate personal API keys or install Ollama locally by combining two built-in options:

1. **Zero-Key Retrieval-Only + Visual Grounding Mode (Built In):** Works immediately out of the box with **zero API keys** and **zero external LLM calls** — runs compound-token BM25, ChromaDB dense retrieval, FlashRank cross-encoder reranking, `[Page X]` evidence excerpts, and PDF page PNG visual previews.
2. **Cloudflare Workers AI Shared Free Proxy (`deploy/cloudflare-worker/`):** Deploy your own OpenAI-compatible Worker backed by Cloudflare Workers AI's **10,000 Neurons/day** free tier (`$0`, no credit card required, hard cap at `00:00 UTC`). When daily quota runs out or the endpoint hits `429`, the UI automatically falls back to **Retrieval-Only** evidence.

---

## Deploy the Cloudflare Workers AI Proxy (3 Minutes)

```bash
cd deploy/cloudflare-worker
npx wrangler login
npx wrangler deploy
```

Wrangler prints your live Worker URL, for example:
`https://hybrid-rag-workers-ai-proxy.<your-subdomain>.workers.dev`

*(Optional)* Protect your Worker with a shared bearer token so only your Streamlit / FastAPI server can call it:

```bash
npx wrangler secret put PROXY_SHARED_TOKEN
```

---

## Connect Advanced Hybrid RAG

Set these variables in `.env` or **Streamlit Cloud > App Settings > Secrets**:

```toml
LLM_PROVIDER = "cloudflare"
LLM_BASE_URL = "https://hybrid-rag-workers-ai-proxy.<your-subdomain>.workers.dev/v1"
LLM_MODEL = "@cf/meta/llama-3.1-8b-instruct"
# Optional if you ran `wrangler secret put PROXY_SHARED_TOKEN`:
LLM_API_KEY = "your-shared-proxy-token"
```

Verify locally with:

```bash
hybrid-rag health
hybrid-rag query data/cloud_architecture_handbook.pdf -q "What triggers ERR_RAFT_QUORUM_409?" --provider cloudflare
```

Or run anytime without any LLM key at all:

```bash
hybrid-rag query data/cloud_architecture_handbook.pdf -q "What triggers ERR_RAFT_QUORUM_409?" --retrieval-only
```
