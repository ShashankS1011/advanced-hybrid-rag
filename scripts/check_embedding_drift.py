"""Check that the embedding model still separates related probe text.

A scheduled run embeds fixed probe sentences with the configured model.
Related pairs must stay clearly closer than unrelated pairs, repeated
embedding of the same text must be identical, and vectors must be finite
with a sane dimension. An optional baseline file adds a centroid drift
check for maintainers who want to pin the expected model behaviour.

Use --offline for a deterministic hashing embedder. That mode exists for
tests and local smoke checks only, it does not measure the real model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RELATED_PAIRS = (
    ("The quarterly revenue grew after the product launch", "Product launch drove quarterly revenue growth"),
    ("Upload a PDF and ask questions about its pages", "Ask questions about pages in an uploaded PDF"),
    (
        "Hybrid search combines keyword search with vector retrieval",
        "Vector retrieval and keyword search power hybrid search",
    ),
    ("Rotate the API key after it was exposed", "Replace the exposed API key and rotate credentials"),
)
UNRELATED_PAIRS = (
    ("The quarterly revenue grew after the product launch", "Preheat the oven before baking the bread"),
    ("Upload a PDF and ask questions about its pages", "The football match ended in a draw"),
    ("The retriever combines keyword and vector search", "Water the plants during the dry season"),
    ("Rotate the API key if it was exposed", "The train arrives at the station at noon"),
)

EmbedFn = Callable[[Sequence[str]], list[list[float]]]


def cosine(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != len(second):
        raise ValueError("vectors must have the same dimension")
    dot = sum(a * b for a, b in zip(first, second, strict=True))
    norm_first = math.sqrt(sum(a * a for a in first))
    norm_second = math.sqrt(sum(b * b for b in second))
    if norm_first == 0 or norm_second == 0:
        raise ValueError("vectors must not be all zero")
    return dot / (norm_first * norm_second)


def hashing_embedder(texts: Sequence[str], dimension: int = 512) -> list[list[float]]:
    """Deterministic bag of words embedder for offline checks."""
    vectors = []
    for text in texts:
        vector = [0.0] * dimension
        stop = {"the", "a", "an", "and", "or", "of", "in", "its", "it", "was", "after", "with", "about"}
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token in stop:
                continue
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:4], "big") % dimension] += 1.0
        vectors.append(vector)
    return vectors


def model_embedder(model_name: str) -> EmbedFn:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, row)) for row in model.encode(list(texts), normalize_embeddings=True)]

    return embed


def evaluate(embed: EmbedFn, margin: float = 0.15) -> dict:
    related_texts = [text for pair in RELATED_PAIRS for text in pair]
    unrelated_texts = [text for pair in UNRELATED_PAIRS for text in pair]
    related_vectors = embed(related_texts)
    unrelated_vectors = embed(unrelated_texts)
    repeat_vector = embed([related_texts[0]])[0]

    all_vectors = related_vectors + unrelated_vectors
    dimensions = {len(vector) for vector in all_vectors}
    if len(dimensions) != 1:
        raise ValueError(f"inconsistent embedding dimensions: {sorted(dimensions)}")
    dimension = dimensions.pop()
    if dimension < 32:
        raise ValueError(f"embedding dimension {dimension} is unexpectedly small")
    if not all(math.isfinite(value) for vector in all_vectors for value in vector):
        raise ValueError("embedding contains non finite values")

    related_scores = [
        cosine(related_vectors[index], related_vectors[index + 1]) for index in range(0, len(related_vectors), 2)
    ]
    unrelated_scores = [
        cosine(unrelated_vectors[index], unrelated_vectors[index + 1]) for index in range(0, len(unrelated_vectors), 2)
    ]
    mean_related = sum(related_scores) / len(related_scores)
    mean_unrelated = sum(unrelated_scores) / len(unrelated_scores)
    deterministic = cosine(related_vectors[0], repeat_vector) > 0.999999
    centroid = [sum(vector[i] for vector in all_vectors) / len(all_vectors) for i in range(dimension)]

    report = {
        "dimension": dimension,
        "mean_related_cosine": round(mean_related, 4),
        "mean_unrelated_cosine": round(mean_unrelated, 4),
        "margin": round(mean_related - mean_unrelated, 4),
        "required_margin": margin,
        "deterministic": deterministic,
        "centroid": centroid,
        "passed": bool(mean_related - mean_unrelated >= margin and deterministic),
    }
    return report


def check_baseline(report: dict, baseline: dict, model_name: str, threshold: float = 0.95) -> float:
    if baseline.get("model") != model_name:
        raise ValueError("baseline model does not match the configured model, regenerate the baseline")
    if baseline.get("dimension") != report["dimension"]:
        raise ValueError("baseline dimension does not match, regenerate the baseline")
    similarity = cosine(report["centroid"], baseline["centroid"])
    if similarity < threshold:
        raise ValueError(f"centroid drift too large: cosine {similarity:.4f} below {threshold}")
    return similarity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL))
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--offline", action="store_true", help="use the hashing embedder instead of the model")
    parser.add_argument("--baseline", type=Path, help="optional baseline JSON to compare against")
    parser.add_argument("--write-baseline", type=Path, help="write a baseline JSON and exit")
    parser.add_argument("--output", type=Path, help="write the JSON report to this path")
    args = parser.parse_args(argv)

    embed = hashing_embedder if args.offline else model_embedder(args.model)
    model_name = "hashing-offline" if args.offline else args.model
    report = evaluate(embed, margin=args.margin)
    report["model"] = model_name

    if args.write_baseline:
        baseline = {"model": model_name, "dimension": report["dimension"], "centroid": report["centroid"]}
        args.write_baseline.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote baseline for {model_name} to {args.write_baseline}")
        return 0

    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        report["baseline_cosine"] = round(check_baseline(report, baseline, model_name), 4)

    public_report = {key: value for key, value in report.items() if key != "centroid"}
    if args.output:
        args.output.write_text(json.dumps(public_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(public_report, indent=2))
    if not report["passed"]:
        print("Embedding drift check failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
