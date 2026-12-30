import datetime
import hashlib
import html
import json
import logging
import os
import sys
import time
from pathlib import Path

# Workaround for ChromaDB requiring SQLite >= 3.35.0 on Linux (Streamlit Community Cloud)
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

# CPU Thread Optimization
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dotenv import find_dotenv, load_dotenv


def _resolve_workspace_root() -> Path:
    cwd = Path.cwd()
    pkg_parent = Path(__file__).resolve().parent.parent
    if (cwd / "data").is_dir() or (cwd / ".env").is_file() or not (pkg_parent / "data").is_dir():
        return cwd
    return pkg_parent


BASE_DIR = _resolve_workspace_root()
_env_file = BASE_DIR / ".env"
if _env_file.exists():
    load_dotenv(dotenv_path=_env_file, override=True)
else:
    load_dotenv(find_dotenv(), override=True)

import streamlit as st

from hybrid_rag.ui_components import CUSTOM_CSS, render_chunk_cards, render_telemetry_chips
from src.config import settings
from src.ingest import compute_file_hash, render_pdf_page_png
from src.pipeline import format_retrieval_only_answer, verify_answer_citations
from src.security import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    check_prompt_security,
    sanitize_error_message,
    sanitize_upload_filename,
)


def resolve_api_key() -> str:
    """Resolves Groq API key strictly from the host environment / .env file or Streamlit secrets."""
    if settings.GROQ_API_KEY and settings.GROQ_API_KEY.strip():
        return settings.GROQ_API_KEY.strip()
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        if hasattr(st, "secrets"):
            possible_keys = [
                "GROQ_API_KEY",
                "groq_api_key",
                "Groq_Api_Key",
                "GROQ_KEY",
                "groq_key",
                "API_KEY",
                "api_key",
            ]
            for k in possible_keys:
                try:
                    if k in st.secrets and str(st.secrets[k]).strip():
                        return str(st.secrets[k]).strip()
                except Exception:
                    pass

            for sec_name in st.secrets:
                try:
                    sec = st.secrets[sec_name]
                    if hasattr(sec, "get") or isinstance(sec, dict):
                        for k in possible_keys:
                            if k in sec and str(sec[k]).strip():
                                return str(sec[k]).strip()
                except Exception:
                    pass
    except Exception:
        pass

    return ""


def _render_telemetry_chips(telemetry: dict) -> None:
    render_telemetry_chips(telemetry)


def _render_chunk_cards(sources: list[dict], evidence_spans: list[dict] | None = None) -> None:
    render_chunk_cards(sources, evidence_spans=evidence_spans)


def _render_pdf_page_preview(doc_paths: tuple[str, ...] | list[str], sources: list[dict], key_prefix: str) -> None:
    pdf_by_name = {os.path.basename(p): p for p in doc_paths if str(p).lower().endswith(".pdf") and os.path.isfile(p)}
    if not pdf_by_name or not sources:
        return
    options: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int]] = set()
    for src in sources:
        fname = str(src.get("file", ""))
        page = src.get("page")
        if fname in pdf_by_name and isinstance(page, int) and page >= 1 and (fname, page) not in seen:
            seen.add((fname, page))
            options.append((fname, page, pdf_by_name[fname]))
    if not options:
        return
    with st.expander(f"Visual PDF Page Grounding ({len(options)} cited page(s))"):
        labels = [f"{fname} — Page {pg}" for fname, pg, _ in options]
        chosen_idx = st.selectbox(
            "Inspect rendered PDF page:",
            range(len(options)),
            format_func=lambda idx: labels[idx],
            key=f"pdf_preview_{key_prefix}",
        )
        fname, pg, path = options[int(chosen_idx)]
        try:
            png_bytes = render_pdf_page_png(path, pg, dpi=140)
            st.image(png_bytes, caption=f"{fname} — Page {pg}", use_container_width=True)
        except Exception as exc:
            st.caption(f"Page preview unavailable: {sanitize_error_message(exc)}")


@st.cache_resource
def get_daily_usage_tracker():
    return {"date": str(datetime.date.today()), "count": 0}


@st.cache_resource(show_spinner="Indexing workspace and loading FlashRank cross-encoder...")
def get_pipeline(paths: tuple[str, ...], content_hash: str):
    from src.pipeline import RAGPipeline, optional_llm_init

    with optional_llm_init():
        return RAGPipeline(list(paths))


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG Engine",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # --- Custom SaaS UI Styling (Zero Emojis, Clean Slate/Indigo Palette) ---
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Synchronize active API key and provider configuration
    active_key = resolve_api_key()
    if active_key:
        settings.GROQ_API_KEY = active_key
        os.environ["GROQ_API_KEY"] = active_key
    provider_ready = settings.is_provider_configured()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger = logging.getLogger(__name__)

    usage_tracker = get_daily_usage_tracker()
    today_str = str(datetime.date.today())
    if usage_tracker.get("date") != today_str:
        usage_tracker["date"] = today_str
        usage_tracker["count"] = 0

    # --- Sidebar Configuration ---
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <p class="brand-title">Hybrid RAG Studio</p>
                <p class="brand-subtitle">v1.4.4 | MIT Open Source</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        remaining_daily = max(0, settings.DAILY_GLOBAL_QUERY_LIMIT - usage_tracker["count"])
        quota_ratio = (
            min(1.0, remaining_daily / settings.DAILY_GLOBAL_QUERY_LIMIT) if settings.DAILY_GLOBAL_QUERY_LIMIT else 0.0
        )

        if provider_ready:
            st.markdown(
                f"""
                <div class="status-card">
                    <div class="status-row">
                        <span style="font-size:0.78rem;font-weight:600;color:#CBD5E1;">Inference Engine</span>
                        <span class="status-pill pill-online"><span class="dot dot-online"></span>Connected</span>
                    </div>
                    <p class="meta-line">Provider: {html.escape(settings.LLM_PROVIDER.upper())} | {html.escape(settings.active_model_name)}</p>
                    <p class="meta-line">Daily Quota: {remaining_daily}/{settings.DAILY_GLOBAL_QUERY_LIMIT} remaining</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(quota_ratio)
        else:
            missing_hint = (
                "No API key configured — Zero-Key Retrieval-Only Search is active."
                if settings.LLM_PROVIDER == "groq"
                else f"Configure LLM_BASE_URL for {settings.LLM_PROVIDER.upper()} (or use Retrieval-Only Search)."
            )
            st.markdown(
                f"""
                <div class="status-card">
                    <div class="status-row">
                        <span style="font-size:0.78rem;font-weight:600;color:#CBD5E1;">Inference Engine</span>
                        <span class="status-pill pill-online"><span class="dot dot-online"></span>Retrieval-Only</span>
                    </div>
                    <p class="meta-line">{html.escape(missing_hint)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        answer_mode_choice = st.radio(
            "Answer Mode",
            options=["Auto (LLM + Fallback)", "Retrieval-Only (No LLM)"],
            index=0 if provider_ready else 1,
            help="Auto uses your configured LLM (Groq, Cloudflare Workers AI, Ollama, or OpenAI-compatible) and automatically falls back to Retrieval-Only evidence when unconfigured or rate-limited.",
        )

        st.subheader("Document Source")
        allowed_exts = sorted(SUPPORTED_UPLOAD_EXTENSIONS)
        allowed_ext_labels = ", ".join(allowed_exts)
        uploaded_files = st.file_uploader(
            f"Upload documents ({allowed_ext_labels})",
            type=[ext.lstrip(".") for ext in allowed_exts],
            accept_multiple_files=True,
            help="Upload one or multiple files. Collections are isolated per workspace via SHA-256 content hashes.",
        )

        data_dir = BASE_DIR / "data"
        available_library_files = (
            sorted(
                f.name for f in data_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_UPLOAD_EXTENSIONS
            )
            if data_dir.is_dir()
            else []
        )
        default_selection = (
            ["cloud_architecture_handbook.pdf"]
            if "cloud_architecture_handbook.pdf" in available_library_files
            else available_library_files[:1]
        )
        selected_library_files = st.multiselect(
            "Or select from data/ library",
            options=available_library_files,
            default=default_selection,
            help="Combine multiple library documents for cross-document Q&A.",
        )

        doc_paths: tuple[str, ...] = ()
        doc_hash = ""
        active_doc_name = ""

        max_ui_upload_bytes = 50 * 1024 * 1024
        if uploaded_files:
            data_dir.mkdir(parents=True, exist_ok=True)
            resolved_paths = []
            names = []
            hashes = []
            for uf in uploaded_files:
                raw_bytes = uf.getbuffer()
                if len(raw_bytes) == 0:
                    st.error(f"Skipped empty file: {uf.name}")
                    continue
                if len(raw_bytes) > max_ui_upload_bytes:
                    st.error(f"Skipped oversized file (>50 MB): {uf.name}")
                    continue
                try:
                    safe_name = sanitize_upload_filename(uf.name, SUPPORTED_UPLOAD_EXTENSIONS)
                except ValueError as exc:
                    st.error(f"Invalid upload '{uf.name}': {exc}")
                    continue
                target_file = data_dir / safe_name
                if os.path.commonpath([str(data_dir.resolve()), str(target_file.resolve())]) != str(data_dir.resolve()):
                    st.error(f"Rejected unsafe destination for file: {uf.name}")
                    continue
                with open(target_file, "wb") as f:
                    f.write(raw_bytes)
                resolved_paths.append(str(target_file))
                names.append(safe_name)
                hashes.append(compute_file_hash(str(target_file)))
            if resolved_paths:
                doc_paths = tuple(resolved_paths)
                doc_hash = (
                    hashlib.sha256("|".join(sorted(hashes)).encode("utf-8")).hexdigest()[:16]
                    if len(hashes) > 1
                    else hashes[0]
                )
                active_doc_name = (
                    names[0]
                    if len(names) == 1
                    else f"{len(names)} files ({', '.join(names[:2])}{'...' if len(names) > 2 else ''})"
                )
                st.session_state["active_doc_name"] = active_doc_name
        elif selected_library_files:
            resolved_paths = []
            hashes = []
            for fname in selected_library_files:
                candidate = data_dir / Path(fname).name
                if candidate.is_file():
                    resolved_paths.append(str(candidate))
                    hashes.append(compute_file_hash(str(candidate)))
            if resolved_paths:
                doc_paths = tuple(resolved_paths)
                doc_hash = (
                    hashlib.sha256("|".join(sorted(hashes)).encode("utf-8")).hexdigest()[:16]
                    if len(hashes) > 1
                    else hashes[0]
                )
                active_doc_name = (
                    selected_library_files[0]
                    if len(selected_library_files) == 1
                    else f"{len(selected_library_files)} files ({', '.join(selected_library_files[:2])}{'...' if len(selected_library_files) > 2 else ''})"
                )
                st.session_state["active_doc_name"] = active_doc_name

        if active_doc_name:
            st.markdown(
                f"""
                <div class="status-card" style="margin-top:0.5rem;">
                    <div class="status-row">
                        <span style="font-size:0.76rem;color:#94A3B8;">Indexed Workspace</span>
                        <span class="meta-line" style="margin:0;">{html.escape(doc_hash)}</span>
                    </div>
                    <p style="font-size:0.83rem;font-weight:600;color:#F8FAFC;margin:0.15rem 0 0 0;word-break:break-word;">
                        {html.escape(active_doc_name)}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        workspace_filenames = [Path(p).name for p in doc_paths]
        selected_doc_filters: list[str] = []
        if len(workspace_filenames) > 1:
            selected_doc_filters = st.multiselect(
                "Filter Query by Document(s)",
                options=workspace_filenames,
                default=[],
                help="Optionally restrict retrieval to specific files within the loaded multi-document workspace.",
            )

        compare_mode = False
        target_a_provider = settings.LLM_PROVIDER
        target_a_model = settings.active_model_name
        target_b_provider = "ollama"
        target_b_model = "llama3.2"
        target_b_url = settings.LLM_BASE_URL or "http://localhost:11434/v1"

        with st.expander("Side-by-Side Model Comparison", expanded=False):
            compare_mode = st.toggle(
                "Compare two providers/models per query",
                value=False,
                help="Retrieve evidence once and compare answers side-by-side (e.g., Groq vs. local Ollama).",
            )
            if compare_mode:
                target_a_provider = st.selectbox(
                    "Model A Provider", ["groq", "cloudflare", "ollama", "openai_compatible"], index=0
                )
                target_a_model = st.text_input("Model A Name", value=settings.GROQ_MODEL)
                target_b_provider = st.selectbox(
                    "Model B Provider", ["ollama", "cloudflare", "groq", "openai_compatible"], index=0
                )
                target_b_model = st.text_input("Model B Name", value="llama3.2")
                target_b_url = st.text_input("Model B Base URL (Ollama / Cloudflare / OpenAI)", value=target_b_url)

        with st.expander("Retrieval & Model Settings", expanded=False):
            adaptive_retrieval = st.toggle(
                "Adaptive Hybrid Weights",
                value=settings.ENABLE_ADAPTIVE_RETRIEVAL,
                help="Dynamically tilts weights toward BM25 for numeric/table queries or toward dense vectors for conceptual questions.",
            )
            settings.ENABLE_ADAPTIVE_RETRIEVAL = adaptive_retrieval

            enable_cache = st.toggle(
                "Semantic Query Cache",
                value=settings.ENABLE_QUERY_CACHE,
                help="Caches repeated standalone questions in memory without consuming API quota.",
            )
            settings.ENABLE_QUERY_CACHE = enable_cache

            rerank_top_n = st.slider(
                "Rerank Top-N Chunks",
                min_value=1,
                max_value=10,
                value=settings.RERANK_TOP_N,
                help="Candidate chunks passed to FlashRank cross-encoder.",
            )
            score_threshold = st.slider(
                "Confidence Score Threshold",
                min_value=0.0,
                max_value=0.95,
                value=float(settings.SCORE_THRESHOLD),
                step=0.05,
                help="Minimum blended relevance score required before passing chunks to the LLM.",
            )
            diversity_weight = st.slider(
                "Diversity Weight (MMR)",
                min_value=0.0,
                max_value=1.0,
                value=float(settings.MMR_DIVERSITY_WEIGHT),
                step=0.05,
                help="Raise it when repeated passages crowd out other sources. 0 ranks by relevance alone.",
            )
            temperature = st.slider(
                "LLM Temperature",
                min_value=0.0,
                max_value=1.0,
                value=settings.TEMPERATURE,
                step=0.05,
                help="Lower values yield more deterministic, grounded answers.",
            )
            settings.RERANK_TOP_N = rerank_top_n
            settings.SCORE_THRESHOLD = score_threshold
            settings.MMR_DIVERSITY_WEIGHT = diversity_weight
            settings.TEMPERATURE = temperature

        ws_key = doc_hash or "default"
        messages_by_doc = st.session_state.setdefault("messages_by_doc", {})
        if st.session_state.get("active_ws_key") != ws_key:
            st.session_state["active_ws_key"] = ws_key
            st.session_state["messages"] = messages_by_doc.get(ws_key, [])

        export_fmt = st.radio("Export Format", options=["Markdown", "JSON"], horizontal=True)
        col_exp, col_clr = st.columns(2)
        with col_exp:
            if st.session_state.get("messages"):
                if export_fmt == "Markdown":
                    export_payload = "# Conversation & Retrieval Audit Report\n\n"
                    export_payload += f"**Workspace:** {st.session_state.get('active_doc_name', 'Document')}\n"
                    export_payload += f"**Timestamp:** {datetime.datetime.now().isoformat()}\n\n---\n\n"
                    for msg in st.session_state.messages:
                        role = "User" if msg["role"] == "user" else "Assistant"
                        export_payload += f"### {role}\n{msg['content']}\n\n"
                        tel = msg.get("telemetry")
                        if isinstance(tel, dict):
                            export_payload += (
                                f"- **Telemetry:** Latency {tel.get('latency_s', 0.0):.2f}s | "
                                f"Cache: {tel.get('cache', 'Miss')} | "
                                f"Chunks: {tel.get('chunks', 0)} | "
                                f"Citations: {tel.get('citation_status', 'N/A')}\n"
                            )
                        srcs = msg.get("sources") or []
                        if srcs:
                            export_payload += "- **Retrieved Evidence:**\n"
                            for s_idx, src in enumerate(srcs, 1):
                                excerpt = str(src.get("text", "")).replace("\n", " ")[:240]
                                export_payload += (
                                    f"  - Chunk #{s_idx} (`{src.get('file', 'Document')}`, "
                                    f"Page {src.get('page', 'N/A')}, Score {src.get('score', 'N/A')}): {excerpt}\n"
                                )
                            export_payload += "\n"
                    export_ext, export_mime = "md", "text/markdown"
                else:
                    export_payload = json.dumps(
                        {
                            "workspace": st.session_state.get("active_doc_name", "Document"),
                            "timestamp": datetime.datetime.now().isoformat(),
                            "messages": st.session_state.messages,
                        },
                        indent=2,
                    )
                    export_ext, export_mime = "json", "application/json"

                st.download_button(
                    f"Export (.{export_ext})",
                    data=export_payload,
                    file_name=f"rag_audit_{datetime.date.today()}.{export_ext}",
                    mime=export_mime,
                    use_container_width=True,
                )
            else:
                st.button("Export", disabled=True, use_container_width=True)

        with col_clr:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                messages_by_doc[ws_key] = []
                st.session_state.last_query_text = ""
                st.session_state.last_query_time = 0.0
                st.rerun()

        st.caption(
            "[GitHub Repository](https://github.com/ShashankS1011/advanced-hybrid-rag) | "
            "[Good First Issues](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22)"
        )

    # --- Top Hero Bar ---
    head_left, head_right = st.columns([5, 1.4], vertical_alignment="center")
    with head_left:
        st.markdown(
            """
            <h1 class="hero-title">Advanced Hybrid RAG Engine</h1>
            <p class="hero-sub">
                Explainable document Q&amp;A combining BM25 keyword retrieval, isolated ChromaDB vector search,
                FlashRank cross-encoder reranking, and grounded Groq streaming.
            </p>
            <div class="stack-badges">
                <span class="stack-badge">PyMuPDF Tables + Multi-Format</span>
                <span class="stack-badge">BM25 + ChromaDB</span>
                <span class="stack-badge">FlashRank TinyBERT</span>
                <span class="stack-badge">Prompt Security Guardrails</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with head_right:
        supported_list = ", ".join(f"`{ext}`" for ext in sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        with st.popover("About & Stack", use_container_width=True):
            st.markdown("**Architecture Pipeline**")
            st.markdown(
                f"""
                1. **Ingestion:** Extracts PDFs with layout tables plus {supported_list} using SHA-256 collection isolation.
                2. **Adaptive Retrieval:** Shifts BM25 vs. dense vector weights automatically based on numeric vs. conceptual query intent.
                3. **Cross-Encoder Reranking:** Rescores candidates via FlashRank `ms-marco-TinyBERT-L-2-v2`.
                4. **Security Guardrails:** Enforces injection filters, request cooldowns, session/daily quotas, and credential redaction.
                """
            )
            st.markdown(
                "[Repository](https://github.com/ShashankS1011/advanced-hybrid-rag) | "
                "[Contributing](https://github.com/ShashankS1011/advanced-hybrid-rag/blob/main/CONTRIBUTING.md) | "
                "[Security Policy](https://github.com/ShashankS1011/advanced-hybrid-rag/blob/main/SECURITY.md)"
            )

    if not provider_ready:
        st.warning(
            "LLM Provider Configuration Required for generative answers: Zero-Key Retrieval-Only Search & Visual Grounding "
            "are active below. To enable generative answers, configure Cloudflare Workers AI (`LLM_PROVIDER=cloudflare`), "
            "`GROQ_API_KEY`, or `ollama` / `openai_compatible`."
        )
    if doc_paths and all(os.path.exists(p) for p in doc_paths):
        try:
            pipeline = get_pipeline(doc_paths, doc_hash)
            doc_pages = pipeline.metrics.get("document_pages", 1)
            doc_chunks = pipeline.metrics.get("chunks_created", 1)
            ext_badge = (
                Path(doc_paths[0]).suffix.upper().lstrip(".") if len(doc_paths) == 1 else f"{len(doc_paths)} FILES"
            )
            adaptive_mode = "Adaptive" if settings.ENABLE_ADAPTIVE_RETRIEVAL else "Static"

            st.markdown(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-label">Active Document</div>
                        <div class="kpi-value">{html.escape(active_doc_name)}</div>
                        <div class="kpi-hint">{html.escape(ext_badge)} | ID {html.escape(doc_hash[:8])}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Indexed Corpus</div>
                        <div class="kpi-value">{doc_pages} Pages / {doc_chunks} Chunks</div>
                        <div class="kpi-hint">all-MiniLM-L6-v2 + BM25</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Reranking Policy</div>
                        <div class="kpi-value">Top-{settings.RERANK_TOP_N} ({html.escape(adaptive_mode)})</div>
                        <div class="kpi-hint">ms-marco-TinyBERT-L-2-v2</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Session Quota</div>
                        <div class="kpi-value">{st.session_state.get("session_queries", 0)} / {settings.MAX_SESSION_QUERIES} Used</div>
                        <div class="kpi-hint">Temp {settings.TEMPERATURE:.2f} | Cache {"On" if settings.ENABLE_QUERY_CACHE else "Off"}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if "messages" not in st.session_state:
                st.session_state.messages = []

            # Welcome Card & Quick Prompts when chat is empty
            if not st.session_state.messages:
                st.markdown(
                    f"""
                    <div class="welcome-box">
                        <p class="welcome-title">Ready to query {html.escape(active_doc_name)}</p>
                        <p class="welcome-desc">
                            Ask a question below or pick a starter prompt. Answers include page-level citations
                            and expandable FlashRank evidence chunks.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if active_doc_name == "cloud_architecture_handbook.pdf":
                qcol1, qcol2, qcol3 = st.columns(3)
                with qcol1:
                    if st.button("SLA & Latency Targets", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What control-plane availability SLA and p99 read latency target does NebulaCloud guarantee?"
                        )
                with qcol2:
                    if st.button("Storage Tier Pricing", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What are the Hot NVMe, Warm Object, and Cold Archive storage rates per GB-month?"
                        )
                with qcol3:
                    if st.button("FY2026 Capacity Risks", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What are the primary operational risks and mitigation POs identified for FY2026?"
                        )

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if isinstance(message.get("telemetry"), dict):
                        _render_telemetry_chips(message["telemetry"])
                    elif message.get("telemetry"):
                        st.caption(message["telemetry"])
                    if message.get("sources"):
                        _render_chunk_cards(message["sources"], evidence_spans=message.get("evidence_spans"))
                        _render_pdf_page_preview(
                            doc_paths, message["sources"], key_prefix=f"hist_{ws_key}_{id(message)}"
                        )

            user_query = None
            if st.session_state.get("pending_query"):
                user_query = st.session_state.pop("pending_query")
            else:
                chat_input_text = st.chat_input(f"Ask a question about {active_doc_name}...")
                if chat_input_text:
                    user_query = chat_input_text

            if user_query:
                sec_check = check_prompt_security(user_query, max_length=settings.MAX_QUERY_LENGTH)
                if not sec_check.is_safe:
                    st.error(sec_check.reason)
                    st.stop()

                now = time.time()
                last_time = st.session_state.get("last_query_time", 0.0)
                last_query = st.session_state.get("last_query_text", "")
                if last_query == user_query.strip() and (now - last_time) < 4.0:
                    st.warning(
                        "Duplicate query detected. Please wait a moment before re-submitting identical requests."
                    )
                    st.stop()

                if (now - last_time) < settings.RATE_LIMIT_SECONDS:
                    st.warning(
                        f"Rate limit active. Please wait {settings.RATE_LIMIT_SECONDS} seconds between requests."
                    )
                    st.stop()

                session_count = st.session_state.get("session_queries", 0)
                if session_count >= settings.MAX_SESSION_QUERIES:
                    st.error(
                        f"Session query limit reached ({settings.MAX_SESSION_QUERIES} queries). "
                        "Please refresh the browser tab to start a new session."
                    )
                    st.stop()

                force_retrieval_only = answer_mode_choice == "Retrieval-Only (No LLM)"
                quota_exhausted = usage_tracker["count"] >= settings.DAILY_GLOBAL_QUERY_LIMIT
                use_retrieval_only = bool(force_retrieval_only or not provider_ready or quota_exhausted)
                ro_notice = None
                if force_retrieval_only:
                    ro_notice = "Retrieval-Only Mode (no LLM call): top-ranked evidence passages:"
                elif not provider_ready:
                    ro_notice = "Zero-Key Retrieval-Only Mode (no LLM configured): top-ranked evidence passages:"
                elif quota_exhausted:
                    ro_notice = "Daily LLM quota reached — switched automatically to Retrieval-Only evidence passages:"

                st.session_state.last_query_time = now
                st.session_state.last_query_text = user_query.strip()
                st.session_state.messages.append({"role": "user", "content": user_query})
                messages_by_doc[ws_key] = st.session_state.messages

                with st.chat_message("user"):
                    st.markdown(user_query)

                with st.chat_message("assistant"):
                    try:
                        prior_history = st.session_state.messages[:-1]
                        req_start = time.time()
                        if compare_mode:
                            compare_targets = [
                                {
                                    "label": f"A ({target_a_provider}: {target_a_model})",
                                    "provider": target_a_provider,
                                    "model": target_a_model,
                                },
                                {
                                    "label": f"B ({target_b_provider}: {target_b_model})",
                                    "provider": target_b_provider,
                                    "model": target_b_model,
                                    "base_url": target_b_url,
                                },
                            ]
                            with st.spinner("Retrieving evidence and querying both models side-by-side..."):
                                comp = pipeline.compare_models(
                                    user_query,
                                    compare_targets,
                                    prior_history,
                                    doc_filter=selected_doc_filters or None,
                                )
                            comp_sources = [
                                {
                                    "file": s.get("file", "Document"),
                                    "page": s.get("page", "N/A"),
                                    "score": f"{s['score']:.4f}" if isinstance(s.get("score"), (int, float)) else "N/A",
                                    "text": s.get("text", ""),
                                }
                                for s in comp.get("sources", [])
                            ]
                            cols = st.columns(len(comp["comparisons"]))
                            summary_parts = []
                            for col_obj, entry in zip(cols, comp["comparisons"]):
                                with col_obj:
                                    st.markdown(f"**{entry['label']}**")
                                    if entry.get("error"):
                                        st.error(sanitize_error_message(Exception(entry["error"])))
                                        summary_parts.append(f"**{entry['label']}**: Error")
                                    else:
                                        st.markdown(entry["answer"])
                                        st.caption(
                                            f"Latency: {entry['latency_ms']:.0f} ms | Citations: {entry['citation_verification'].get('status', 'n/a')}"
                                        )
                                        summary_parts.append(
                                            f"**{entry['label']}** ({entry['latency_ms']:.0f} ms):\n{entry['answer']}"
                                        )
                            _render_chunk_cards(comp_sources)
                            combined_md = "\n\n---\n\n".join(summary_parts)
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": combined_md,
                                    "sources": comp_sources,
                                }
                            )
                            messages_by_doc[ws_key] = st.session_state.messages
                            usage_tracker["count"] += 1
                            st.session_state.session_queries = session_count + 1
                        else:
                            cached_res = (
                                None
                                if selected_doc_filters
                                else pipeline.get_cached_answer(
                                    user_query, prior_history, retrieval_only=use_retrieval_only
                                )
                            )

                            if cached_res is not None:
                                full_answer = cached_res["answer"]
                                st.markdown(full_answer)
                                gen_elapsed = time.time() - req_start
                                sources_info = [
                                    {
                                        "file": s.get("file", "Document"),
                                        "page": s.get("page", "N/A"),
                                        "score": f"{s['score']:.4f}"
                                        if isinstance(s.get("score"), (int, float))
                                        else "N/A",
                                        "text": s.get("text", ""),
                                    }
                                    for s in cached_res.get("sources", [])
                                ]
                                cache_label = "Retrieval-Only (Cached)" if use_retrieval_only else "Hit (Instant)"
                                retrieval_meta = getattr(pipeline, "last_retrieval_meta", {})
                            else:
                                with st.spinner("Retrieving candidates and reranking with FlashRank..."):
                                    docs = (
                                        pipeline.retrieve_chunks(
                                            user_query, prior_history, doc_filter=selected_doc_filters
                                        )
                                        if selected_doc_filters
                                        else pipeline.retrieve_chunks(user_query, prior_history)
                                    )

                                if not docs:
                                    no_results = "No relevant chunks were found for that question. Try rephrasing it or adjust retrieval settings."
                                    st.warning(no_results)
                                    st.session_state.messages.append({"role": "assistant", "content": no_results})
                                    messages_by_doc[ws_key] = st.session_state.messages
                                    st.stop()

                                sources_info = []
                                structured_sources = []
                                for doc in docs:
                                    file_name = doc.metadata.get("source_file", "Document")
                                    page_num = doc.metadata.get("page_number", "N/A")
                                    score = getattr(doc, "relevance_score", None)
                                    sources_info.append(
                                        {
                                            "file": file_name,
                                            "page": page_num,
                                            "score": f"{score:.4f}" if isinstance(score, (int, float)) else "N/A",
                                            "text": doc.page_content,
                                        }
                                    )
                                    structured_sources.append(
                                        {
                                            "file": file_name,
                                            "page": page_num if isinstance(page_num, int) else 1,
                                            "score": score,
                                            "text": doc.page_content,
                                        }
                                    )

                                if use_retrieval_only:
                                    full_answer = format_retrieval_only_answer(user_query, docs, notice=ro_notice)
                                    st.markdown(full_answer)
                                    gen_elapsed = time.time() - req_start
                                    cache_label = "Retrieval-Only"
                                else:
                                    try:
                                        response_generator = pipeline.stream_answer(
                                            user_query,
                                            docs,
                                            prior_history,
                                        )
                                        full_answer = st.write_stream(response_generator)
                                        usage_tracker["count"] += 1
                                        cache_label = "Miss" if not selected_doc_filters else "Filtered"
                                    except Exception as llm_exc:
                                        logger.warning("LLM stream failed, falling back to retrieval-only: %s", llm_exc)
                                        full_answer = format_retrieval_only_answer(
                                            user_query,
                                            docs,
                                            notice=(
                                                "LLM temporarily unavailable — showing Retrieval-Only evidence "
                                                f"({sanitize_error_message(llm_exc)}):"
                                            ),
                                        )
                                        st.markdown(full_answer)
                                        cache_label = "Retrieval-Only Fallback"
                                    gen_elapsed = time.time() - req_start

                                if not selected_doc_filters:
                                    pipeline.store_cached_answer(
                                        user_query,
                                        {
                                            "answer": str(full_answer).strip(),
                                            "sources": structured_sources,
                                            "retrieved_chunks": docs,
                                            "query": user_query,
                                            "cached": False,
                                            "mode": "retrieval_only" if use_retrieval_only else "rag",
                                        },
                                        prior_history,
                                        retrieval_only=use_retrieval_only,
                                    )
                                st.session_state.session_queries = session_count + 1
                                retrieval_meta = getattr(pipeline, "last_retrieval_meta", {})

                            pages = sorted({s["page"] for s in sources_info if s["page"] != "N/A"})
                            pages_str = ", ".join([f"Page {p}" for p in pages])
                            source_files = sorted({s["file"] for s in sources_info})
                            files_str = ", ".join([f"`{f}`" for f in source_files])
                            citation_footer = (
                                f"\n\n**Sources:** {files_str} ({pages_str})"
                                if sources_info
                                else "\n\n**Sources:** `Document` (N/A)"
                            )
                            st.markdown(citation_footer)

                            citation_check = verify_answer_citations(str(full_answer), sources_info)
                            telemetry_data = {
                                "latency_s": gen_elapsed,
                                "cache": cache_label,
                                "chunks": len(sources_info),
                                "dense_weight": retrieval_meta.get("dense_weight", settings.DENSE_WEIGHT),
                                "sparse_weight": retrieval_meta.get("sparse_weight", settings.SPARSE_WEIGHT),
                                "mode": "Adaptive" if settings.ENABLE_ADAPTIVE_RETRIEVAL else "Static",
                                "sub_queries": len(retrieval_meta.get("sub_queries", [user_query])),
                                "citation_status": citation_check["status"],
                                "cited_pages": citation_check["cited_pages"],
                            }
                            _render_telemetry_chips(telemetry_data)
                            _render_chunk_cards(sources_info, evidence_spans=citation_check.get("evidence_spans"))
                            _render_pdf_page_preview(
                                doc_paths, sources_info, key_prefix=f"live_{ws_key}_{int(req_start * 1000)}"
                            )

                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": str(full_answer) + citation_footer,
                                    "sources": sources_info,
                                    "telemetry": telemetry_data,
                                    "evidence_spans": citation_check.get("evidence_spans", []),
                                }
                            )
                            messages_by_doc[ws_key] = st.session_state.messages
                    except Exception as exc:
                        logger.exception("Search or generation failed")
                        safe_error = sanitize_error_message(exc)
                        st.error(f"Search or generation failed: {safe_error}")
                        st.session_state.messages.append({"role": "assistant", "content": f"Error: {safe_error}"})
                        messages_by_doc[ws_key] = st.session_state.messages

        except Exception as exc:
            logger.exception("Error initializing the RAG pipeline")
            st.error(f"Error initializing the RAG pipeline: {sanitize_error_message(exc)}")
    else:
        supported_list = ", ".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        st.info(f"Please upload a supported document ({supported_list}) in the sidebar to begin.")


if __name__ == "__main__":
    main()
