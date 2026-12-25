# How to read the benchmark metrics

Start with the [benchmark commands and published results](../README.md#evaluation--retrieval-benchmarks).
In the 20-query public example, adaptive hybrid finds the evidence for 16 queries
and BM25 finds it for 15. BM25 puts the evidence first more often (12 queries
versus 11). If you pass only one chunk to the generator, check Rank-1 first.
If you pass all four, inspect the missed questions before trading away speed.

## Retrieval comparisons

`--suite public` and `--compare` evaluate retrieval alone. K is the maximum
number of chunks inspected per query. Keep K, the document, chunking, question
set and hardware fixed when comparing runs. Check the reported page, chunk and
query counts first. A different count can mean the input changed.

| Metric | What counts | How to read a change |
| --- | --- | --- |
| Evidence Recall@K | Share of queries where **all** expected terms occur across the combined top K chunks, using case-insensitive substring matching. | Higher is better. One more hit adds 5 percentage points on 20 queries or 10 on a single 10-query public corpus. |
| Missed Queries (public) | Count of queries that fail the evidence check. The JSON `misses` list names them. | Lower is better. Compare the actual questions even at equal counts. One gain can hide a new miss. |
| Rank-1 (public) | Share of queries where the first chunk alone contains all expected terms. | Higher is better. A 5-point gain on 20 queries means one more first-chunk success. |
| Page Hit@K (PDF comparison) | Share of queries with the expected page anywhere in the top K. The page can match even when the evidence is missing. | Higher is better. One query moves this by 33.3 points on the three-question sample or 16.7 on the six-question research paper. |
| MRR@K | Mean reciprocal rank. Give each query 1 divided by the first qualifying rank, or zero for no qualifying chunk. | Higher is better. Moving one hit from rank 2 to rank 1 adds 0.5 to its contribution, or 0.025 to the mean over 20 queries. |
| Avg Latency (ms) | Mean time spent invoking the retriever per query, including any reranking. Indexing and answer generation are outside the timer. | Lower is better. Repeat warm runs on the same machine. A saving smaller than run-to-run variation is hard to interpret. |

**Example.** Suppose the expected terms are `red` and `blue`. Chunk 1 contains
only `red` and chunk 2 only `blue`. At K = 2 this earns a recall hit. In the
public suite it earns zero for both Rank-1 and reciprocal rank because neither
chunk contains both terms. In a PDF comparison, a chunk on the expected page
also qualifies for reciprocal rank if it contains *any* expected term. If only
chunk 2 is on that page, Page Hit is 1 and reciprocal rank is 0.5.

`--compare` selects the research questions when the PDF path contains
`research_paper` (case-insensitive) and the sample questions otherwise.
Check the [built-in questions](../src/eval_suites.py) match your PDF.

## Single-suite answers

The default mode evaluates generated answers. Each question gets equal weight.
With N questions, a change from 0 to 1 on one question moves a mean by 1/N.
Inspect `details` in the JSON before interpreting a gain, especially on small sets.

| Metric | Interpretation |
| --- | --- |
| Retrieval Hit Rate (`context_coverage`) | Higher means more queries returned at least one chunk. Even an irrelevant chunk counts. Check the retrieved text if coverage rises without better answers. |
| Citation Accuracy | Higher means a larger share of citations matched page tags in the retrieved context. Uncited answers score zero. Check the cited text yourself since a page match alone cannot establish support. |
| Lexical Overlap Score (`lexical_similarity`) | Higher means more shared words. The score divides the number of distinct shared lowercased tokens by the number in either answer. Paraphrases can score low. Missing reference answers receive 1, so check reference coverage. |
| Faithfulness Score | Higher means more sentences passed the support check. Numbers must occur in the context and at least 35% of eligible content tokens must match when present. Recognized abstentions score 1. Check whether a rise reflects more abstentions. |
| Hallucination Rate | Lower is better. This is one minus faithfulness, so the same change appears in both scores. Review `unsupported_claims` to see which sentences failed. |

For saved reports, check the logs for `LLM generation skipped in evaluation`.
Versions with this [fallback](https://github.com/ShashankS1011/advanced-hybrid-rag/issues/261)
can substitute reference text after a generation error. Exclude those runs
from model comparisons.

`--no-faithfulness` skips the last two checks. With `--ragas`, optional
[faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)
checks claim support, [answer relevancy](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/)
checks whether the response addresses the question, and [context precision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/)
rewards useful chunks near the top. Higher is better for all three. Keep the
judge and settings fixed and repeat close comparisons. A skipped metric has
no score.
