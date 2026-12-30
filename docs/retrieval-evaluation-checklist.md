# Retrieval evaluation checklist

Use this checklist when changing indexing, chunking, embeddings, reranking, or hybrid search settings. It helps show whether a change improves retrieval rather than only changing the answers.

## Prepare the test set

- Keep a fixed set of representative questions with known source documents.
- Include exact term questions, paraphrased questions, and questions with no good answer.
- Record the expected document or passage for each question.
- Keep private or sensitive source text out of shared test data.

## Run the comparison

1. Record the current settings and results before making a change.
2. Change one major setting at a time where practical.
3. Check whether the expected source appears in the top results.
4. Review false positives that look relevant but do not support the answer.
5. Compare answer quality, latency, and cost alongside retrieval quality.

## Review failures

Classify each failure as a missing document, poor chunking, weak ranking, stale index, or unsupported generation. This makes the next fix clearer than a single overall score.

## Report the result

Include the test set size, settings changed, before and after results, and a few representative failures. State any limits in the test data so readers do not overgeneralise the result.
