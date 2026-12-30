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
from src.ingest import compute_file_hash, render_pdf_page_png_with_highlights
from src.llm_providers import check_provider_health
from src.pipeline import assess_evidence_support, format_retrieval_only_answer, verify_answer_citations
from src.security import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    check_prompt_security,
    sanitize_error_message,
    sanitize_upload_filename,
)


def resolve_api_key() -> str:
    """Resolves the Groq key with hosted secrets taking precedence.

    Streamlit secrets are checked first so a corrected hosted secret cannot be
    shadowed by a stale environment or settings value from an earlier deploy.
    """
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
            for key_name in possible_keys:
                try:
                    if key_name in st.secrets and str(st.secrets[key_name]).strip():
                        return str(st.secrets[key_name]).strip()
                except Exception:
                    pass
            for section_name in st.secrets:
                try:
                    section = st.secrets[section_name]
                    if hasattr(section, "get") or isinstance(section, dict):
                        for key_name in possible_keys:
                            if key_name in section and str(section[key_name]).strip():
                                return str(section[key_name]).strip()
                except Exception:
                    pass
    except Exception:
        pass

    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    if settings.GROQ_API_KEY and settings.GROQ_API_KEY.strip():
        return settings.GROQ_API_KEY.strip()
    return ""


@st.cache_data(ttl=300, show_spinner=False)
def _cached_provider_health(provider: str, model: str, credential_fingerprint: str) -> dict:
    """Caches provider health without storing the credential in the cache key."""
    _ = (provider, model, credential_fingerprint)
    return check_provider_health(timeout_seconds=3.0)


def _provider_health(active_key: str) -> dict:
    credential = active_key or settings.LLM_API_KEY or settings.LLM_BASE_URL
    fingerprint = hashlib.sha256(credential.encode("utf-8")).hexdigest()[:16] if credential else "none"
    return _cached_provider_health(settings.LLM_PROVIDER, settings.active_model_name, fingerprint)


def _display_document_name(name: str) -> str:
    return name.replace("_", " ").replace(" (1)", "").strip()


def _render_telemetry_chips(telemetry: dict) -> None:
    render_telemetry_chips(telemetry)


def _render_chunk_cards(sources: list[dict], evidence_spans: list[dict] | None = None) -> None:
    render_chunk_cards(sources, evidence_spans=evidence_spans)


def _render_pdf_page_preview(
    doc_paths: tuple[str, ...] | list[str],
    sources: list[dict],
    key_prefix: str,
    evidence_spans: list[dict] | None = None,
    insufficient_evidence: bool = False,
) -> None:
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
    label = (
        f"Closest PDF pages to inspect ({len(options)} page(s))"
        if insufficient_evidence
        else f"See it in the PDF ({len(options)} source page(s))"
    )
    with st.expander(label):
        labels = [f"{fname} — Page {pg}" for fname, pg, _ in options]
        chosen_idx = st.selectbox(
            "Choose a page:",
            range(len(options)),
            format_func=lambda idx: labels[idx],
            key=f"pdf_preview_{key_prefix}",
        )
        fname, pg, path = options[int(chosen_idx)]
        highlight_texts = [
            str(span.get("quote", ""))
            for span in evidence_spans or []
            if str(span.get("file", "")) == fname and int(span.get("page", 0) or 0) == pg
        ]
        try:
            png_bytes, highlight_count = render_pdf_page_png_with_highlights(
                path, pg, dpi=140, highlight_texts=highlight_texts
            )
            caption = f"{_display_document_name(fname)} · Page {pg}"
            if highlight_count:
                caption += f" · {highlight_count} highlighted source(s)"
            else:
                caption += " · exact highlight not found"
            st.image(png_bytes, caption=caption, use_container_width=True)
        except Exception as exc:
            st.caption(f"Page preview unavailable: {sanitize_error_message(exc)}")


@st.cache_resource
def get_daily_usage_tracker():
    return {"date": str(datetime.date.today()), "count": 0}


@st.cache_resource(show_spinner="Preparing your documents...")
def get_pipeline(paths: tuple[str, ...], content_hash: str):
    from src.pipeline import RAGPipeline, optional_llm_init

    with optional_llm_init():
        return RAGPipeline(list(paths))


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG Engine",
        layout="wide",
        initial_sidebar_state="auto",
    )

    # --- Custom SaaS UI Styling (Zero Emojis, Clean Slate/Indigo Palette) ---
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Synchronize active API key and provider configuration
    active_key = resolve_api_key()
    if active_key:
        settings.GROQ_API_KEY = active_key
        os.environ["GROQ_API_KEY"] = active_key
    provider_configured = settings.is_provider_configured()
    provider_health = (
        _provider_health(active_key)
        if provider_configured
        else {
            "status": "not_configured",
            "available": False,
            "message": "Written answers are not set up. Source search is on.",
        }
    )
    if (
        st.session_state.get("generation_unavailable_fingerprint")
        == hashlib.sha256((active_key or settings.LLM_API_KEY or settings.LLM_BASE_URL).encode("utf-8")).hexdigest()[
            :16
        ]
    ):
        provider_health = {
            "status": "unavailable",
            "available": False,
            "message": "Written answers are unavailable right now. Source search is on.",
        }
    provider_ready = bool(provider_health.get("available"))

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
                <p class="brand-title">Document Answers</p>
                <p class="brand-subtitle">v1.6.0 | MIT Open Source</p>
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
                        <span style="font-size:0.78rem;font-weight:600;color:#CBD5E1;">Answer service</span>
                        <span class="status-pill pill-online"><span class="dot dot-online"></span>Ready</span>
                    </div>
                    <p class="meta-line">Written answers are ready.</p>
                    <p class="meta-line">Written answers left today: {remaining_daily}/{settings.DAILY_GLOBAL_QUERY_LIMIT} remaining</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(quota_ratio)
        else:
            missing_hint = str(
                provider_health.get("message") or "Written answers are unavailable. Source search is on."
            )
            st.markdown(
                f"""
                <div class="status-card">
                    <div class="status-row">
                        <span style="font-size:0.78rem;font-weight:600;color:#CBD5E1;">Answer service</span>
                        <span class="status-pill pill-offline"><span class="dot dot-offline"></span>Source search only</span>
                    </div>
                    <p class="meta-line">{html.escape(missing_hint)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        answer_mode_choice = st.radio(
            "How should answers appear?",
            options=["Write an answer for me", "Show sources only"],
            index=0 if provider_ready else 1,
            key=f"answer_mode_{provider_health.get('status', 'unknown')}",
            help="Choose a written answer, or see the exact source text without a written answer.",
        )
        if provider_configured and not provider_ready:
            st.caption("Written answers are unavailable right now, so source search is on.")

        st.subheader("Choose documents")
        allowed_exts = sorted(SUPPORTED_UPLOAD_EXTENSIONS)
        allowed_ext_labels = ", ".join(allowed_exts)
        uploaded_files = st.file_uploader(
            f"Upload documents ({allowed_ext_labels})",
            type=[ext.lstrip(".") for ext in allowed_exts],
            accept_multiple_files=True,
            help="Upload one or more files, up to 50 MB each.",
        )
        st.caption(
            "Privacy: uploaded files are stored in this app so they can be searched. "
            "Do not upload confidential documents to a public demo."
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
            "Or choose a sample document",
            options=available_library_files,
            default=default_selection,
            help="You can choose more than one sample. Each document set keeps its own chat.",
            format_func=_display_document_name,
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
                        <span style="font-size:0.76rem;color:#A8B3C7;">Ready to search</span>
                        <span class="meta-line" style="margin:0;">{len(doc_paths)} document(s)</span>
                    </div>
                    <p style="font-size:0.83rem;font-weight:600;color:#F8FAFC;margin:0.15rem 0 0 0;word-break:break-word;">
                        {html.escape(_display_document_name(active_doc_name))}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        workspace_filenames = [Path(p).name for p in doc_paths]
        selected_doc_filters: list[str] = []
        if len(workspace_filenames) > 1:
            selected_doc_filters = st.multiselect(
                "Search only these documents",
                options=workspace_filenames,
                default=[],
                help="Leave empty to search every selected document.",
            )

        compare_mode = False
        target_a_provider = settings.LLM_PROVIDER
        target_a_model = settings.active_model_name
        target_b_provider = "groq"
        target_b_model = "llama-3.3-70b-versatile"
        target_b_url = settings.LLM_BASE_URL

        with st.expander("Compare two answer services", expanded=False):
            compare_mode = st.toggle(
                "Compare answers side by side",
                value=False,
                help="Ask once and compare two written answers using the same sources.",
            )
            if compare_mode:
                target_a_provider = st.selectbox(
                    "First service", ["groq", "cloudflare", "ollama", "openai_compatible"], index=0
                )
                target_a_model = st.text_input("First model name", value=settings.GROQ_MODEL)
                target_b_provider = st.selectbox(
                    "Second service", ["groq", "cloudflare", "ollama", "openai_compatible"], index=0
                )
                default_b_model = "llama3.2" if target_b_provider == "ollama" else target_b_model
                target_b_model = st.text_input("Second model name", value=default_b_model)
                default_b_url = target_b_url or ("http://localhost:11434/v1" if target_b_provider == "ollama" else "")
                target_b_url = st.text_input("Second service address", value=default_b_url)
                if target_b_provider == "ollama" and "localhost" in target_b_url:
                    st.warning("This local option only works when the app runs on your own computer.")

        with st.expander("Advanced settings", expanded=False):
            adaptive_retrieval = st.toggle(
                "Smart search balance",
                value=True,
                key="setting_adaptive_retrieval",
                help="Automatically balances exact words, numbers, and meaning when searching.",
            )
            settings.ENABLE_ADAPTIVE_RETRIEVAL = adaptive_retrieval

            enable_cache = st.toggle(
                "Remember repeated questions",
                value=True,
                key="setting_enable_cache",
                help="Reuse a recent answer when you ask the same question again.",
            )
            settings.ENABLE_QUERY_CACHE = enable_cache

            rerank_top_n = st.slider(
                "Sources to check",
                min_value=1,
                max_value=10,
                value=4,
                key="setting_rerank_top_n",
                help="How many matching sections the app checks before answering.",
            )
            score_threshold = st.slider(
                "Minimum source match",
                min_value=0.0,
                max_value=0.95,
                value=0.0,
                step=0.05,
                key="setting_score_threshold",
                help="Higher values are stricter. Lower values show more possible sources.",
            )
            diversity_weight = st.slider(
                "Show varied sources",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                key="setting_diversity_weight",
                help="Raise this when similar passages crowd out other useful sources.",
            )
            temperature = st.slider(
                "Answer creativity",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.05,
                key="setting_temperature",
                help="Lower values keep written answers closer to the document.",
            )
            settings.RERANK_TOP_N = rerank_top_n
            settings.SCORE_THRESHOLD = score_threshold
            settings.MMR_DIVERSITY_WEIGHT = diversity_weight
            settings.TEMPERATURE = temperature
            if temperature > 0.5:
                st.warning("Higher creativity can make factual answers less consistent.")
            if score_threshold > 0.8:
                st.info("This setting is very strict and may hide useful sources.")
            if st.button("Reset advanced settings", use_container_width=True):
                st.session_state["setting_adaptive_retrieval"] = True
                st.session_state["setting_enable_cache"] = True
                st.session_state["setting_rerank_top_n"] = 4
                st.session_state["setting_score_threshold"] = 0.0
                st.session_state["setting_diversity_weight"] = 0.0
                st.session_state["setting_temperature"] = 0.1
                st.rerun()

        ws_key = doc_hash or "default"
        messages_by_doc = st.session_state.setdefault("messages_by_doc", {})
        previous_ws_key = st.session_state.get("active_ws_key")
        if previous_ws_key != ws_key:
            st.session_state["active_ws_key"] = ws_key
            existing_messages = st.session_state.get("messages", []) if previous_ws_key is None else []
            st.session_state["messages"] = messages_by_doc.setdefault(ws_key, existing_messages)
            if previous_ws_key:
                st.caption("Document set changed. Each document set keeps its own chat.")

        export_fmt = st.radio("Download format", options=["Markdown", "JSON"], horizontal=True)
        col_exp, col_clr = st.columns(2)
        with col_exp:
            if st.session_state.get("messages"):
                if export_fmt == "Markdown":
                    export_payload = "# Document Answers Chat\n\n"
                    export_payload += f"**Document:** {st.session_state.get('active_doc_name', 'Document')}\n"
                    export_payload += f"**Timestamp:** {datetime.datetime.now().isoformat()}\n\n---\n\n"
                    for msg in st.session_state.messages:
                        role = "User" if msg["role"] == "user" else "Assistant"
                        export_payload += f"### {role}\n{msg['content']}\n\n"
                        tel = msg.get("telemetry")
                        if isinstance(tel, dict):
                            export_payload += (
                                f"- **Answer details:** Time {tel.get('latency_s', 0.0):.2f}s | "
                                f"Saved answer: {tel.get('cache', 'Miss')} | "
                                f"Sources checked: {tel.get('chunks', 0)} | "
                                f"Source check: {tel.get('citation_status', 'N/A')}\n"
                            )
                        srcs = msg.get("sources") or []
                        if srcs:
                            export_payload += "- **Sources:**\n"
                            for s_idx, src in enumerate(srcs, 1):
                                excerpt = str(src.get("text", "")).replace("\n", " ")[:240]
                                export_payload += (
                                    f"  - Source {s_idx} (`{src.get('file', 'Document')}`, "
                                    f"Page {src.get('page', 'N/A')}, Match {src.get('score', 'N/A')}): {excerpt}\n"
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
            if st.button(
                "Clear Chat",
                use_container_width=True,
                disabled=not bool(st.session_state.get("messages")),
            ):
                st.session_state["confirm_clear_chat"] = True
        if st.session_state.get("confirm_clear_chat"):
            st.warning("Clear this chat? You can undo immediately after clearing.")
            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                if st.button("Confirm clear", use_container_width=True):
                    st.session_state["cleared_messages_backup"] = list(st.session_state.get("messages", []))
                    st.session_state.messages = []
                    messages_by_doc[ws_key] = []
                    st.session_state.last_query_text = ""
                    st.session_state.last_query_time = 0.0
                    st.session_state["confirm_clear_chat"] = False
                    st.rerun()
            with cancel_col:
                if st.button("Cancel", use_container_width=True):
                    st.session_state["confirm_clear_chat"] = False
                    st.rerun()
        elif st.session_state.get("cleared_messages_backup") and not st.session_state.get("messages"):
            if st.button("Undo clear chat", use_container_width=True):
                restored = st.session_state.pop("cleared_messages_backup")
                st.session_state.messages = restored
                messages_by_doc[ws_key] = restored
                st.rerun()

        st.caption(
            "[GitHub Repository](https://github.com/ShashankS1011/advanced-hybrid-rag) | "
            "[Beginner issues](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22)"
        )

    # --- Top Hero Bar ---
    head_left, head_right = st.columns([5, 1.4], vertical_alignment="center")
    with head_left:
        st.markdown(
            """
            <h1 class="hero-title">Ask Your Documents</h1>
            <p class="hero-sub">
                Ask a question in plain words. See the answer, check the exact source, and get a clear no answer when the document does not say.
            </p>
            <div class="stack-badges">
                <span class="stack-badge">PDF and office files</span>
                <span class="stack-badge">Exact source check</span>
                <span class="stack-badge">Highlighted pages</span>
                <span class="stack-badge">Honest no answer</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with head_right:
        supported_list = ", ".join(f"`{ext}`" for ext in sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        with st.popover("How it works", use_container_width=True):
            st.markdown("**Three simple steps**")
            st.markdown(
                f"""
                1. **Choose a document.** Use a sample or upload your own file. Supported files include {supported_list}.
                2. **Ask in plain words.** The app searches for the most relevant sections.
                3. **Check the source.** Open the highlighted page before trusting the answer.
                4. **Privacy:** Uploaded files are stored in this app so they can be searched. Do not upload confidential documents to a public demo.
                """
            )
            st.markdown(
                "[Repository](https://github.com/ShashankS1011/advanced-hybrid-rag) | "
                "[Contributing](https://github.com/ShashankS1011/advanced-hybrid-rag/blob/main/CONTRIBUTING.md) | "
                "[Security Policy](https://github.com/ShashankS1011/advanced-hybrid-rag/blob/main/SECURITY.md)"
            )

    if not provider_ready:
        st.info("Source search is on. Ask a question and check the exact source without written answers.")
    if doc_paths and all(os.path.exists(p) for p in doc_paths):
        try:
            pipeline = get_pipeline(doc_paths, doc_hash)
            doc_pages = pipeline.metrics.get("document_pages", 1)
            doc_chunks = pipeline.metrics.get("chunks_created", 1)
            ext_badge = (
                Path(doc_paths[0]).suffix.upper().lstrip(".") if len(doc_paths) == 1 else f"{len(doc_paths)} FILES"
            )

            st.markdown(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-label">Document</div>
                        <div class="kpi-value">{html.escape(_display_document_name(active_doc_name))}</div>
                        <div class="kpi-hint">{html.escape(ext_badge)} · ready to search</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Document size</div>
                        <div class="kpi-value">{doc_pages} {"Page" if doc_pages == 1 else "Pages"} / {doc_chunks} {"Section" if doc_chunks == 1 else "Sections"}</div>
                        <div class="kpi-hint">ready for questions</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Sources checked</div>
                        <div class="kpi-value">{settings.RERANK_TOP_N} best matches</div>
                        <div class="kpi-hint">checked before answering</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Questions used</div>
                        <div class="kpi-value">{st.session_state.get("session_queries", 0)} / {settings.MAX_SESSION_QUERIES} Used</div>
                        <div class="kpi-hint">in this visit</div>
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
                        <p class="welcome-title">Try asking about {html.escape(_display_document_name(active_doc_name))}</p>
                        <p class="welcome-desc">
                            Start with a sample question, open the highlighted source, then try a question the document cannot answer.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if active_doc_name == "cloud_architecture_handbook.pdf":
                qcol1, qcol2 = st.columns(2)
                with qcol1:
                    if st.button("Service promise and speed", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What control-plane availability SLA and p99 read latency target does NebulaCloud guarantee?"
                        )
                    if st.button("Risks next year", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What are the primary operational risks and mitigation POs identified for FY2026?"
                        )
                with qcol2:
                    if st.button("Storage prices", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What are the Hot NVMe, Warm Object, and Cold Archive storage rates per GB-month?"
                        )
                    if st.button("Question with no answer", use_container_width=True):
                        st.session_state["pending_query"] = "What is the CEO favorite color?"

            for message_index, message in enumerate(st.session_state.messages):
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if isinstance(message.get("telemetry"), dict):
                        _render_telemetry_chips(message["telemetry"])
                    elif message.get("telemetry"):
                        st.caption(message["telemetry"])
                    if message.get("sources"):
                        _render_chunk_cards(message["sources"], evidence_spans=message.get("evidence_spans"))
                        _render_pdf_page_preview(
                            doc_paths,
                            message["sources"],
                            key_prefix=f"hist_{ws_key}_{message_index}",
                            evidence_spans=message.get("evidence_spans"),
                            insufficient_evidence=(
                                isinstance(message.get("telemetry"), dict)
                                and message["telemetry"].get("citation_status") == "insufficient"
                            ),
                        )
                    if message["role"] == "assistant":
                        with st.expander("Save or rate this answer"):
                            st.download_button(
                                "Download this answer",
                                data=str(message["content"]),
                                file_name=f"rag_answer_{message_index + 1}.md",
                                mime="text/markdown",
                                key=f"download_answer_{ws_key}_{message_index}",
                            )
                            feedback_key = f"feedback_{ws_key}_{message_index}"
                            feedback = st.feedback("thumbs", key=feedback_key)
                            if feedback is not None:
                                st.caption("Thanks. Feedback is kept in this browser session.")

            user_query = None
            if st.session_state.get("pending_query"):
                user_query = st.session_state.pop("pending_query")
            else:
                chat_input_text = st.chat_input(
                    f"Ask a question about {_display_document_name(active_doc_name)}...",
                    max_chars=settings.MAX_QUERY_LENGTH,
                )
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
                    st.warning("You just asked that. Please wait a moment before asking again.")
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

                force_retrieval_only = answer_mode_choice == "Show sources only"
                quota_exhausted = usage_tracker["count"] >= settings.DAILY_GLOBAL_QUERY_LIMIT
                use_retrieval_only = bool(force_retrieval_only or not provider_ready or quota_exhausted)
                ro_notice = None
                if force_retrieval_only:
                    ro_notice = "What the document says:"
                elif not provider_ready:
                    ro_notice = "What the document says:"
                elif quota_exhausted:
                    ro_notice = "Today written answer limit is reached. What the document says:"

                st.session_state.last_query_time = now
                st.session_state.last_query_text = user_query.strip()
                st.session_state.messages.append({"role": "user", "content": user_query})
                messages_by_doc[ws_key] = st.session_state.messages

                with st.chat_message("user"):
                    st.markdown(user_query)

                should_rerun_after_answer = False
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
                                            f"Latency: {entry['latency_ms']:.0f} ms | Source check: {entry['citation_verification'].get('status', 'n/a')}"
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
                            if any(not entry.get("error") for entry in comp["comparisons"]):
                                usage_tracker["count"] += 1
                            st.session_state.session_queries = session_count + 1
                            should_rerun_after_answer = True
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
                                st.session_state.session_queries = session_count + 1
                            else:
                                with st.spinner("Searching your documents..."):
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
                                    st.session_state.session_queries = session_count + 1
                                    should_rerun_after_answer = True
                                    docs = []

                                sources_info = []
                                structured_sources = []
                                evidence_support = (
                                    assess_evidence_support(user_query, docs)
                                    if docs
                                    else {
                                        "supported": False,
                                        "coverage": 0.0,
                                        "best_score": 0.0,
                                        "reason": "no_evidence",
                                    }
                                )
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

                                if not docs:
                                    full_answer = no_results
                                    gen_elapsed = time.time() - req_start
                                    cache_label = "No evidence"
                                elif use_retrieval_only or not evidence_support["supported"]:
                                    full_answer = format_retrieval_only_answer(user_query, docs, notice=ro_notice)
                                    st.markdown(full_answer)
                                    gen_elapsed = time.time() - req_start
                                    cache_label = (
                                        "Retrieval-Only" if evidence_support["supported"] else "Insufficient evidence"
                                    )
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
                                        credential = active_key or settings.LLM_API_KEY or settings.LLM_BASE_URL
                                        st.session_state["generation_unavailable_fingerprint"] = hashlib.sha256(
                                            credential.encode("utf-8")
                                        ).hexdigest()[:16]
                                        _cached_provider_health.clear()
                                        full_answer = format_retrieval_only_answer(
                                            user_query,
                                            docs,
                                            notice="Generation is unavailable right now. What the document says:",
                                        )
                                        st.markdown(full_answer)
                                        cache_label = "Retrieval-Only Fallback"
                                    gen_elapsed = time.time() - req_start

                                if docs and not selected_doc_filters:
                                    pipeline.store_cached_answer(
                                        user_query,
                                        {
                                            "answer": str(full_answer).strip(),
                                            "sources": structured_sources,
                                            "retrieved_chunks": docs,
                                            "query": user_query,
                                            "cached": False,
                                            "mode": (
                                                "insufficient_evidence"
                                                if not evidence_support["supported"]
                                                else "retrieval_only"
                                                if use_retrieval_only
                                                else "rag"
                                            ),
                                        },
                                        prior_history,
                                        retrieval_only=use_retrieval_only,
                                    )
                                st.session_state.session_queries = session_count + 1
                                retrieval_meta = getattr(pipeline, "last_retrieval_meta", {})

                            citation_check = verify_answer_citations(str(full_answer), sources_info)
                            pages = sorted({s["page"] for s in sources_info if s["page"] != "N/A"})
                            pages_str = ", ".join([f"Page {p}" for p in pages])
                            source_files = sorted({s["file"] for s in sources_info})
                            files_str = ", ".join([f"`{_display_document_name(f)}`" for f in source_files])
                            if citation_check["status"] == "insufficient":
                                citation_footer = (
                                    f"\n\n**Nearest sources inspected:** {files_str} ({pages_str})"
                                    if sources_info
                                    else ""
                                )
                            elif sources_info:
                                citation_footer = f"\n\n**Sources:** {files_str} ({pages_str})"
                            else:
                                citation_footer = ""
                            if citation_footer:
                                st.markdown(citation_footer)
                            support_for_telemetry = assess_evidence_support(user_query, sources_info)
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
                                "evidence_coverage": support_for_telemetry["coverage"],
                                "best_evidence_score": support_for_telemetry["best_score"],
                            }
                            _render_telemetry_chips(telemetry_data)
                            _render_chunk_cards(sources_info, evidence_spans=citation_check.get("evidence_spans"))
                            _render_pdf_page_preview(
                                doc_paths,
                                sources_info,
                                key_prefix=f"live_{ws_key}_{int(req_start * 1000)}",
                                evidence_spans=citation_check.get("evidence_spans"),
                                insufficient_evidence=citation_check.get("status") == "insufficient",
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
                            should_rerun_after_answer = True
                    except Exception as exc:
                        logger.exception("Search or generation failed")
                        safe_error = sanitize_error_message(exc)
                        st.error(f"Search or generation failed: {safe_error}")
                        st.session_state.messages.append({"role": "assistant", "content": f"Error: {safe_error}"})
                        messages_by_doc[ws_key] = st.session_state.messages
                        should_rerun_after_answer = True
                if should_rerun_after_answer:
                    st.rerun()

        except Exception as exc:
            logger.exception("Error initializing the RAG pipeline")
            st.error(f"Error initializing the RAG pipeline: {sanitize_error_message(exc)}")
    else:
        supported_list = ", ".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        st.info(f"Please upload a supported document ({supported_list}) in the sidebar to begin.")


if __name__ == "__main__":
    main()
