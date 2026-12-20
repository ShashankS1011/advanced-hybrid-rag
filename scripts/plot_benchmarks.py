"""Plot a saved public or PDF retrieval comparison using only the standard library."""

import argparse
import json
import math
from pathlib import Path
from textwrap import wrap
from xml.etree import ElementTree as ET

INK = "#1c2732"
MUTED = "#53616a"
TRACK = "#e8e7df"
ROW_HEIGHT = 90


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


def render(report: dict) -> str:
    rows, k, hit = read_metrics(report)
    public = hit == "rank1_hit_rate"
    scores = [
        ("evidence_recall", f"Evidence Recall@{k}", "#235d82"),
        (hit, f"Rank-1 Hit@{k}" if public else f"Page Hit@{k}", "#984211" if public else "#704d83"),
        ("mrr", f"MRR@{k}", "#287367"),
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
            "fill": INK,
        },
    )
    title = "Public retrieval benchmark" if public else "PDF retrieval comparison"
    ET.SubElement(svg, "title", id="title").text = title
    description = [f"Retrieval at top {k}. Latency bars scale to the slowest strategy."]

    def label(parent, x, y, text, *, size=13, bold=False, end=False, color=INK, mono=False):
        attrs = {
            "font-size": str(size),
            "font-family": "monospace" if mono else "system-ui, sans-serif",
            "font-weight": "600" if bold else "400",
            "text-anchor": "end" if end else "start",
        }
        ET.SubElement(parent, "text", x=str(x), y=str(y), fill=color, attrib=attrs).text = text

    def bar(parent, x, y, width, fraction, color):
        ET.SubElement(parent, "rect", x=str(x), y=str(y), width=str(width), height="9", fill=TRACK)
        ET.SubElement(parent, "rect", x=str(x), y=str(y), width=f"{width * fraction:.3f}", height="9", fill=color)

    ET.SubElement(svg, "rect", width="880", height=str(height), fill="#faf9f5")
    label(svg, 24, 37, title, size=22, bold=True)
    label(svg, 856, 37, f"Top K = {k}", end=True, color=MUTED)
    label(svg, 24, 79, "Strategy", bold=True)
    label(svg, 218, 79, "Retrieval scores", bold=True)
    label(svg, 218, 101, "Higher is better", color=MUTED)
    label(svg, 360, 101, "0", color=MUTED)
    label(svg, 544, 101, "1", color=MUTED, end=True)
    label(svg, 652, 79, "Latency (ms)", bold=True)
    label(svg, 856, 79, "Lower is better", size=12, color=MUTED, end=True)
    label(svg, 652, 101, "0", color=MUTED)
    if peak:
        label(svg, 772, 101, f"{peak:.2f}", color=MUTED, end=True)
    for i, row in enumerate(rows):
        y = 118 + i * ROW_HEIGHT
        group = ET.SubElement(svg, "g")
        name = row["strategy"]
        ET.SubElement(group, "title").text = name
        ET.SubElement(group, "rect", x="24", y=str(y), width="832", height="1", fill="#d4d6ce")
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
        bar(group, 652, y + 41, 120, latency / peak if peak else 0, MUTED)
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
    args = parser.parse_args()
    try:
        if args.output.exists() and args.input.samefile(args.output):
            parser.error("choose a different output path from the input report")
        report = json.loads(args.input.read_text(encoding="utf-8"))
        args.output.write_text(render(report), encoding="utf-8")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
