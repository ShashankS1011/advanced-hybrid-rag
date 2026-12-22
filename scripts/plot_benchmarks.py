"""Plot a saved public or PDF retrieval comparison using only the standard library."""

import argparse
import json
import math
from pathlib import Path
from textwrap import wrap
from xml.etree import ElementTree as ET

ROW_HEIGHT = 90

# Each theme only changes colours: the layout, bar geometry and labels are the same.
THEMES = {
    "light": {
        "surface": "#faf9f5",
        "ink": "#1c2732",
        "muted": "#53616a",
        "track": "#e8e7df",
        "rule": "#d4d6ce",
        "recall": "#235d82",
        "hit": {"public": "#984211", "pdf": "#704d83"},
        "mrr": "#287367",
    },
    "dark": {
        "surface": "#0B1120",
        "ink": "#e6edf3",
        "muted": "#9aa7b4",
        "track": "#243247",
        "rule": "#2c3a50",
        "recall": "#63a9d6",
        "hit": {"public": "#e0904c", "pdf": "#b48fd6"},
        "mrr": "#4fc0a8",
    },
}


def read_metrics(report):
    rows = report.get("results") if isinstance(report, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected non-empty results from --suite public or --compare")
    k = report.get("top_k")
    if type(k) is not int or k < 1:
        raise ValueError("expected a positive top_k")

    # The public corpus scores the first result. PDF comparisons score a page anywhere in the top K.
    public = report.get("suite") == "public"
    hit = "rank1_hit_rate" if public else "page_hit_rate"
    other = "page_hit_rate" if public else "rank1_hit_rate"
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or other in row or hit not in row:
            raise ValueError(f"expected {hit} in results[{i}]")
        name = row.get("strategy")
        if not isinstance(name, str) or not name.strip() or not name.isprintable():
            raise ValueError(f"invalid strategy in results[{i}]")
        for key in ("evidence_recall", hit, "mrr", "avg_latency_ms"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {key} in results[{i}]")
            if key != "avg_latency_ms" and value > 1:
                raise ValueError(f"{key} must be between 0 and 1 in results[{i}]")
    return rows, k, hit


def render(report: dict, *, theme: str = "light", title: str | None = None) -> str:
    rows, k, hit = read_metrics(report)
    if theme not in THEMES:
        raise ValueError(f"unknown theme: {theme}")
    colors = THEMES[theme]
    public = hit == "rank1_hit_rate"
    scores = [
        ("evidence_recall", f"Evidence Recall@{k}", colors["recall"]),
        (hit, f"Rank-1 Hit@{k}" if public else f"Page Hit@{k}", colors["hit"]["public" if public else "pdf"]),
        ("mrr", f"MRR@{k}", colors["mrr"]),
    ]
    peak = max(row["avg_latency_ms"] for row in rows)
    height = 134 + ROW_HEIGHT * len(rows)
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": f"0 0 880 {height}",
            "role": "img",
            "aria-labelledby": "title desc",
            "fill": colors["ink"],
        },
    )
    heading = title if title is not None else ("Public retrieval benchmark" if public else "PDF retrieval comparison")
    ET.SubElement(svg, "title", id="title").text = heading
    description = [f"Retrieval at top {k}. Latency bars scale to the slowest strategy."]

    def label(parent, x, y, text, *, size=13, bold=False, end=False, color=None, mono=False):
        attrs = {
            "font-size": str(size),
            "font-family": "monospace" if mono else "system-ui, sans-serif",
            "font-weight": "600" if bold else "400",
            "text-anchor": "end" if end else "start",
        }
        ET.SubElement(parent, "text", x=str(x), y=str(y), fill=color or colors["ink"], attrib=attrs).text = text

    def bar(parent, x, y, width, fraction, color):
        ET.SubElement(parent, "rect", x=str(x), y=str(y), width=str(width), height="9", fill=colors["track"])
        ET.SubElement(parent, "rect", x=str(x), y=str(y), width=f"{width * fraction:.3f}", height="9", fill=color)

    ET.SubElement(svg, "rect", width="880", height=str(height), fill=colors["surface"])
    label(svg, 24, 37, heading, size=22, bold=True)
    label(svg, 856, 37, f"Top K = {k}", end=True, color=colors["muted"])
    label(svg, 24, 79, "Strategy", bold=True)
    label(svg, 218, 79, "Retrieval scores", bold=True)
    label(svg, 218, 101, "Higher is better", color=colors["muted"])
    label(svg, 360, 101, "0", color=colors["muted"])
    label(svg, 544, 101, "1", color=colors["muted"], end=True)
    label(svg, 652, 79, "Latency (ms)", bold=True)
    label(svg, 856, 79, "Lower is better", size=12, color=colors["muted"], end=True)
    label(svg, 652, 101, "0", color=colors["muted"])
    if peak:
        label(svg, 772, 101, f"{peak:.2f}", color=colors["muted"], end=True)
    for i, row in enumerate(rows):
        y = 118 + i * ROW_HEIGHT
        group = ET.SubElement(svg, "g")
        name = row["strategy"]
        ET.SubElement(group, "title").text = name
        ET.SubElement(group, "rect", x="24", y=str(y), width="832", height="1", fill=colors["rule"])
        lines = wrap(name, 21 if name.isascii() else 11, max_lines=3, placeholder="…")
        for j, line in enumerate(lines):
            label(group, 24, y + 50 + 18 * j - 9 * (len(lines) - 1), line, bold=True, mono=True)

        description.append(name + ".")
        for j, (key, metric, color) in enumerate(scores):
            cy = y + 28 + 22 * j
            value = row[key]
            label(group, 218, cy, metric, color=color)
            bar(group, 360, cy - 9, 184, value, color)
            display = f"{value:.4f}" if key == "mrr" else f"{value:.2%}"
            label(group, 617, cy, display, mono=True, end=True)
            description.append(f"{metric} {display}.")

        latency = row["avg_latency_ms"]
        bar(group, 652, y + 41, 120, latency / peak if peak else 0, colors["muted"])
        label(group, 856, y + 50, f"{latency:.2f}", mono=True, end=True)
        description.append(f"Average latency {latency:.2f} ms.")
    ET.SubElement(svg, "desc", id="desc").text = " ".join(description)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("evaluation_report.json"),
        help="Saved comparison JSON (default: evaluation_report.json)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("comparison.svg"), help="SVG destination (default: comparison.svg)"
    )
    parser.add_argument("--theme", choices=sorted(THEMES), default="light", help="Colour theme (default: light)")
    parser.add_argument("--title", default=None, help="Override the chart title")
    args = parser.parse_args()
    try:
        if args.output.exists() and args.input.samefile(args.output):
            parser.error("choose a different output path from the input report")
        report = json.loads(args.input.read_text(encoding="utf-8"))
        args.output.write_text(render(report, theme=args.theme, title=args.title), encoding="utf-8")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
