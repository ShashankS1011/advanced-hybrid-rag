"""Reusable CSS styling and HTML presentation components for the Streamlit UI."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.config import settings

CUSTOM_CSS = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }

    /* Sidebar Polish */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
    }

    /* Brand Header */
    .brand-box {
        padding: 0.25rem 0 0.75rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
        margin-bottom: 1rem;
    }
    .brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .brand-subtitle {
        font-size: 0.78rem;
        color: #A8B3C7;
        margin: 0.2rem 0 0 0;
    }

    /* Status Pill Cards */
    .status-card {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.75rem;
    }
    .status-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.35rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
    }
    .pill-online {
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .pill-offline {
        background: rgba(239, 68, 68, 0.14);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-online { background-color: #10B981; }
    .dot-offline { background-color: #EF4444; }
    .meta-line {
        font-size: 0.76rem;
        color: #A8B3C7;
        margin: 0.2rem 0 0 0;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Main Hero Header */
    .hero-title {
        font-size: 1.95rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #F8FAFC;
        margin: 0 0 0.3rem 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #A8B3C7;
        margin: 0 0 0.85rem 0;
        line-height: 1.5;
    }
    .stack-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 1.15rem;
    }
    .stack-badge {
        font-size: 0.74rem;
        font-weight: 500;
        color: #CBD5E1;
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 6px;
        padding: 0.22rem 0.55rem;
    }

    /* KPI Metric Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.25rem;
    }
    @media (max-width: 820px) {
        .kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .hero-title { font-size: 1.55rem; }
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
    @media (max-width: 540px) {
        .kpi-grid { grid-template-columns: 1fr; }
        .hero-title { font-size: 1.35rem; }
        div[data-testid="stChatMessage"] { padding: 0.75rem; }
    }
    button, [role="button"], input, textarea, select { min-height: 2.5rem; }
    button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible {
        outline: 3px solid #A5B4FC !important;
        outline-offset: 2px;
    }
    .score-track {
        height: 0.42rem;
        background: rgba(148, 163, 184, 0.18);
        border-radius: 999px;
        overflow: hidden;
        margin: 0.35rem 0 0.55rem 0;
    }
    .score-fill {
        height: 100%;
        background: linear-gradient(90deg, #6366F1, #22C55E);
        border-radius: 999px;
    }
    .evidence-note {
        color: #A8B3C7;
        font-size: 0.8rem;
        line-height: 1.45;
        margin: 0.25rem 0 0.75rem 0;
    }
    .kpi-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.72) 0%, rgba(17, 24, 39, 0.82) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #A8B3C7;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.15rem;
        font-weight: 600;
        color: #F8FAFC;
        word-break: break-word;
        line-height: 1.3;
    }
    .kpi-hint {
        font-size: 0.73rem;
        color: #9AA8BE;
        margin-top: 0.25rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Welcome Card */
    .welcome-box {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin: 0.5rem 0 1rem 0;
    }
    .welcome-title {
        font-size: 1rem;
        font-weight: 600;
        color: #E2E8F0;
        margin: 0 0 0.35rem 0;
    }
    .welcome-desc {
        font-size: 0.86rem;
        color: #A8B3C7;
        margin: 0;
        line-height: 1.5;
    }

    /* Telemetry Chips */
    .telemetry-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.65rem;
        margin-bottom: 0.35rem;
    }
    .tel-chip {
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
        color: #A8B3C7;
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 6px;
        padding: 0.18rem 0.5rem;
    }
    .tel-chip-accent {
        color: #A5B4FC;
        border-color: rgba(99, 102, 241, 0.32);
        background: rgba(99, 102, 241, 0.12);
    }

    /* Citation Chunk Cards */
    .chunk-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-left: 3px solid #6366F1;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.6rem;
    }
    .chunk-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.4rem;
        font-size: 0.78rem;
        font-weight: 600;
        color: #E2E8F0;
    }
    .chunk-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #A5B4FC;
        background: rgba(99, 102, 241, 0.15);
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
    }
    .chunk-body {
        font-size: 0.82rem;
        color: #CBD5E1;
        line-height: 1.5;
        white-space: pre-wrap;
    }
    .chunk-span {
        margin-top: 0.45rem;
        padding: 0.35rem 0.55rem;
        border-radius: 6px;
        background: rgba(16, 185, 129, 0.10);
        border: 1px solid rgba(16, 185, 129, 0.28);
        font-size: 0.76rem;
        color: #A7F3D0;
    }

    /* Chat Message Polish */
    div[data-testid="stChatMessage"] {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.75rem;
    }

    /* Button Polish */
    .stButton > button {
        min-height: 2.5rem;
        padding: 0.45rem 0.75rem;
        white-space: normal;
        overflow: visible;
        border-radius: 8px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        font-size: 0.84rem;
        font-weight: 500;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    .stButton > button:hover {
        border-color: #6366F1;
    }
    </style>
"""


def build_telemetry_html(telemetry: dict[str, Any]) -> str:
    """Formats query latency, cache, weight, and citation status badges as escaped HTML."""
    latency = float(telemetry.get("latency_s", 0.0) or 0.0)
    cache_label = str(telemetry.get("cache", "Miss"))
    chunks_count = int(telemetry.get("chunks", 0) or 0)
    dense_w = float(telemetry.get("dense_weight", settings.DENSE_WEIGHT))
    sparse_w = float(telemetry.get("sparse_weight", settings.SPARSE_WEIGHT))
    mode = str(telemetry.get("mode", "Adaptive"))
    sub_q = int(telemetry.get("sub_queries", 1) or 1)
    cit_status = telemetry.get("citation_status", "")
    evidence_coverage = telemetry.get("evidence_coverage")
    coverage_html = (
        f'<span class="tel-chip">Evidence coverage {float(evidence_coverage):.0%}</span>'
        if isinstance(evidence_coverage, (int, float))
        else ""
    )
    cited_pages = telemetry.get("cited_pages", [])

    if cit_status == "verified" and cited_pages:
        pages_tag = ", ".join(f"P{p}" for p in cited_pages)
        cit_html = f'<span class="tel-chip tel-chip-accent">Citations: Verified ({html.escape(pages_tag)})</span>'
    elif cit_status == "insufficient":
        cit_html = '<span class="tel-chip">Evidence: Insufficient</span>'
    elif cit_status == "weak":
        cit_html = '<span class="tel-chip">Citations: Weak match</span>'
    elif cit_status == "unverified":
        cit_html = '<span class="tel-chip">Citations: Unverified</span>'
    elif cit_status == "uncited":
        cit_html = '<span class="tel-chip">Citations: None</span>'
    else:
        cit_html = ""

    cache_cls = "tel-chip tel-chip-accent" if "Hit" in cache_label else "tel-chip"
    return (
        '<div class="telemetry-bar">'
        f'<span class="tel-chip">Latency {latency:.2f}s</span>'
        f'<span class="{cache_cls}">Cache: {html.escape(cache_label)}</span>'
        f'<span class="tel-chip">Evidence Chunks: {chunks_count}</span>'
        f'<span class="tel-chip">{html.escape(mode)} ({dense_w:.1f} Dense / {sparse_w:.1f} Sparse)</span>'
        f'<span class="tel-chip">Sub-queries: {sub_q}</span>'
        f"{coverage_html}"
        f"{cit_html}"
        "</div>"
    )


def build_chunk_card_html(
    idx: int,
    src: dict[str, Any],
    matched_quotes: list[str] | None = None,
) -> str:
    """Formats one source chunk card with safe HTML escaping and optional matched quote provenance."""
    fname = html.escape(str(src.get("file", "Document")))
    page = html.escape(str(src.get("page", "N/A")))
    score = html.escape(str(src.get("score", "N/A")))
    raw_text = str(src.get("text", ""))
    excerpt = raw_text[:480] + "..." if len(raw_text) > 480 else raw_text
    safe_excerpt = html.escape(excerpt)

    quote_html = ""
    if matched_quotes:
        safe_quote = html.escape(str(matched_quotes[0]))
        quote_html = f'<div class="chunk-span"><strong>Matched Span:</strong> &ldquo;{safe_quote}&rdquo;</div>'

    try:
        score_value = max(0.0, min(1.0, float(src.get("score"))))
    except (TypeError, ValueError):
        score_value = 0.0
    score_width = round(score_value * 100)
    return (
        '<div class="chunk-card">'
        '<div class="chunk-header">'
        f"<span>Evidence {idx} · {fname} · Page {page}</span>"
        f'<span class="chunk-score">Relevance {score}</span>'
        "</div>"
        f'<div class="score-track" role="img" aria-label="Relevance {score_width} percent">'
        f'<div class="score-fill" style="width:{score_width}%"></div></div>'
        f'<div class="chunk-body">{safe_excerpt}</div>'
        f"{quote_html}"
        "</div>"
    )


def render_telemetry_chips(telemetry: dict[str, Any]) -> None:
    st.markdown(build_telemetry_html(telemetry), unsafe_allow_html=True)


def render_chunk_cards(sources: list[dict[str, Any]], evidence_spans: list[dict[str, Any]] | None = None) -> None:
    if not sources:
        return
    quotes_by_index: dict[int, list[str]] = {}
    fallback_quotes: dict[tuple[str, str], list[str]] = {}
    for span in evidence_spans or []:
        quote = str(span.get("quote", "")).strip()
        if not quote:
            continue
        source_index = span.get("source_index")
        if isinstance(source_index, int):
            quotes_by_index.setdefault(source_index, []).append(quote)
        else:
            key = (str(span.get("file", "")), str(span.get("page", "")))
            fallback_quotes.setdefault(key, []).append(quote)

    with st.expander(f"Source Evidence and Relevance Scores ({len(sources)} chunks)"):
        st.markdown(
            '<p class="evidence-note">Scores show relative retrieval strength. '
            "Matched spans show the exact passage used for citation checking.</p>",
            unsafe_allow_html=True,
        )
        used_fallback: set[tuple[str, str]] = set()
        for idx, src in enumerate(sources, 1):
            matched_quotes = quotes_by_index.get(idx - 1)
            if not matched_quotes:
                key = (str(src.get("file", "")), str(src.get("page", "")))
                if key not in used_fallback and fallback_quotes.get(key):
                    matched_quotes = fallback_quotes[key]
                    used_fallback.add(key)
            st.markdown(build_chunk_card_html(idx, src, matched_quotes=matched_quotes), unsafe_allow_html=True)
