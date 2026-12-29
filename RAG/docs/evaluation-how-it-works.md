# How the Current Evaluation Actually Works — Mechanism Walkthrough

*Companion to `evaluation-strategies.md`, which covers **why** these metrics and why RAGAS/DeepEval/TruLens were deferred. This one covers **how the thing that exists actually runs** — what it measures, what it can't, and how much its numbers are worth.*

## Problem statement
`evaluate_retrieval.py` produces two numbers — Hit Rate and MRR — and those numbers have been quoted in the plan, in the decisions log, and in the strategy docs as evidence that retrieval works. But a number is only evidence if you know precisely what was measured and what the measurement is blind to. Right now the harness is understood as "it scored 0.909," which is not enough to know when to trust it, when a change is real, or what a miss is actually telling you.

## What it evaluates — and what it does not
It scores **retrieval only**: `search()` in `step04_hybrid_search.py`, meaning the whole chain of BM25 + vector search → RRF fusion → reranking → relevance threshold → parent promotion. It ends where retrieval ends.

It does **not** evaluate generation. Nothing in this harness looks at an answer, a citation, or a refusal. That was the correct sequencing decision when it was built (there was no generation step yet), but it is now a real gap: `step05_generate.py` exists, has run for real, and is completely unmeasured. Everything the generation layer does — grounding, citation validity, refusing when coverage is insufficient — is currently verified by reading output by eye, which is exactly the practice this harness was created to replace for retrieval.

## The ground truth
`eval/retrieval_eval_set.json` — 11 hand-written questions over the 5-note test corpus. Each entry carries:

- **`query`** — the question as a user might type it.
- **`expected_source_file`** — which note holds the answer.
- **`expected_header_contains`** — an optional case-insensitive substring of the header path. Needed because some notes produce several distinct parent chunks: `note2-nested.md` contributes 3 of the 11 questions, so "the right file" alone would score a wrong chunk from the right file as correct.
- **`difficulty`** — `exact` (6) or `paraphrase` (5). This split is not decoration: the exact/paraphrase gap is the specific effect HyDE was built to address, so averaging the two together would hide the thing most worth watching.
- **`note`** — why the question was written and what it is probing.

Distribution across the corpus: `note2-nested.md` 3, and 2 each from `note1-flat.md`, `note3-lists-code.md`, `note4-many-small.md`, `note5-no-headers.md`.

## The mechanism, one question at a time
For each of the 11 entries the harness does four things:

1. **Run the real pipeline.** `search(query, verbose=False, cache=cache)` — the genuine retrieval path, not a mock. Whatever `CANDIDATE_POOL`, `FINAL_TOP_K`, the rerank backend, the threshold and the transform mode are set to at that moment is what gets measured.
2. **Resolve identity.** `search()` returns `(parent_id, score)` pairs — positional IDs, not content. `resolve_promoted()` looks each one up through the same `load_parents()` the pipeline itself uses, producing `source_file` and `header_path` so results can be compared against the labels.
3. **Find the rank.** `find_expected_rank()` walks the resolved list in order and returns the 1-indexed position of the first result matching both the expected file and (when set) the header substring. If nothing matches, it returns `None` — a genuine miss, meaning the correct chunk was not in the returned results at all.
4. **Score it.** `hit = rank is not None`, and `reciprocal_rank = 1/rank`, or `0.0` on a miss.

No LLM is involved anywhere in the scoring. Correctness is decided by identity comparison against a known-correct reference, which makes the whole thing deterministic, free, and instant. This is methodologically the same idea as RAGAS's *non-LLM* context precision/recall — hand-implemented rather than imported, to avoid a dependency chain that exists mainly to wrap a judge model these particular metrics don't need.

## The two metrics, and why they currently read identically
**Hit Rate@k** — the fraction of questions where the correct chunk appeared *anywhere* in the returned results. It answers "was the right thing in there at all," which is the coarsest useful question.

**MRR (Mean Reciprocal Rank)** — the mean of 1/rank. It answers the sharper question: *how far down*. Rank 1 and rank 3 are identical to Hit Rate, but very different in practice — rank 3 means two irrelevant chunks reach the generation prompt ahead of the correct one, competing for the model's attention and for context budget.

The last real run reported **Hit Rate 0.909 and MRR 0.909 — exactly equal**, and that equality is easy to misread as a coincidence or a bug. It is neither, and it is informative: **every single hit landed at rank 1.** When every hit is at rank 1, each hit contributes 1.0 to both metrics and each miss contributes 0.0 to both, so the two necessarily coincide. The moment any correct chunk lands at rank 2 or 3, MRR drops below Hit Rate and the gap between them becomes the signal. Reading them as one number loses that.

One structural caveat on MRR here: with `FINAL_TOP_K = 3`, reciprocal rank can only ever be 1.0, 0.5, 0.333, or 0. It is a four-valued scale, not a continuous one — which makes it coarse, and makes small MRR movements jumpy rather than gradual.

## What the current numbers actually say
From the most recent recorded run (Sept 14, `eval/results/20260914T151510Z.json`):

| | Hit Rate | MRR | n |
|---|---|---|---|
| Overall | 0.909 | 0.909 | 11 |
| `exact` | 1.000 | 1.000 | 6 |
| `paraphrase` | 0.800 | 0.800 | 5 |

Ten of eleven questions hit at rank 1. The single failure is **`docker-02`** — *"Why doesn't my container pick up changes after I edit the Dockerfile?"*, a paraphrase of the build-cache gotcha in `note1-flat.md`. Its rank is `None`: the correct chunk did not appear in the top 3 at all. It missed with HyDE actively running and a real hypothetical passage generated, meaning it survived every mitigation in the pipeline — hybrid search, reranking, parent/child promotion, and query transformation.

## Results are archived, not just printed
Every run writes a full record to `eval/results/<UTC timestamp>.json`: the overall figures, the difficulty breakdown, and the complete per-question detail including the returned list for each query. That last part is what makes runs diffable — you can see not just that a score moved but *which question* moved and *what came back instead*. Three runs are currently recorded, all from Sept 14.

## The query embedding cache
The harness re-runs the same fixed question set after every retrieval-affecting change, and most of those changes — `CANDIDATE_POOL`, the reranker, the threshold, chunk size — cannot affect query embedding at all. Without caching, each re-run would burn a HyDE generation call plus a Titan embedding call per question for a result that provably cannot have changed.

`query_cache.py` stores the final embedding vector per query, keyed on `transform_mode | embed_model_id | hyde_model_id | query`. One subtlety in that key is worth understanding: **`hyde_model_id` is deliberately blanked when the transform mode isn't `hyde`.** A vector produced with transformation off cannot have been influenced by the HyDE model, so entries must collide regardless of what `HYDE_MODEL_ID` happens to be configured as — otherwise an unrelated HyDE model change would silently invalidate cache entries it had no bearing on.

The cache is loaded once, passed into every `search()` call, and written back once at the end of the run rather than per question. It is opt-in through `search(cache=...)`, and `evaluate_retrieval.py` is the only caller that opts in — the interactive CLI stays uncached on purpose so ad hoc querying still exercises HyDE's real variation. What the cache does *not* key on is the HyDE prompt template, so changing that requires deleting `eval/query_embedding_cache.json` by hand to force a re-embed.

## How it is itself tested
The three scoring functions — `resolve_promoted`, `find_expected_rank`, `reciprocal_rank` — are pure: plain data in, plain data out, no FAISS and no AWS. `tests/test_evaluate_retrieval.py` covers them with 6 unit tests against synthetic parent lists, including the header-disambiguation path, a genuine miss, and an empty result list. This matters more than it might seem: a scoring bug would silently corrupt every number the harness has ever produced, and these are the only tests standing between that and the decisions log.

## Limitations — what these numbers cannot tell you
Stated bluntly, because the figures above have been quoted as evidence and their weight should be understood honestly.

**Eleven questions is very small.** One question is worth roughly 9 percentage points. The entire distance between 0.909 and a perfect 1.000 is a single query. No change to the pipeline can currently be shown to have "improved retrieval" in any way distinguishable from noise — a difference of one or two questions is well inside the range that resampling the question set would produce by itself. Every number this harness reports should be read as directional, not as a measurement.

**The questions were written by the person who wrote the corpus.** They are a proxy for user queries, authored with full knowledge of what the notes contain and how they are worded. Real queries are messier: typos, missing context, assumed shared knowledge, and — most importantly — questions about things that simply are not in the corpus.

**There are no negative cases.** Every question has a correct answer somewhere in the notes. Nothing tests the case where the corpus genuinely doesn't cover the question and retrieval *should* come back empty. That is a real hole, because the generation layer's cheapest and most reliable refusal path fires precisely when `search()` returns `[]` — and this harness cannot currently tell you whether the relevance threshold is permissive enough to let weak, wrong chunks through instead. The pipeline's own real runs have twice surfaced barely-above-threshold matches, which is exactly the behaviour a negative case would pin down.

**Only the first correct chunk counts.** Both metrics stop at the first match. A question needing two chunks to be answerable is scored the same as one needing a single chunk, so partial coverage is invisible.

**A miss says *that*, never *where*.** `docker-02` returns `None` and the harness stops there. It cannot distinguish BM25 never surfacing the chunk, vector search ranking it too low, RRF ordering losing it, the reranker scoring it down, the threshold cutting it, or promotion deduping it away. Those have completely different fixes. Diagnosis still requires re-running that single query with `verbose=True` and reading the intermediate stages — which is why `docker-02` has remained an open item rather than a fixed one.

## What's deferred
Generation-quality evaluation is the significant one: faithfulness (are the answer's claims actually supported by the retrieved sources), answer relevancy, and refusal correctness — the last being the only real check on the known weakness that prompted refusal depends on the model choosing to comply. A larger and more adversarial question set. Negative cases. Per-stage attribution for misses. All are tracked with reasoning in `evaluation-strategies.md` and `docs/rag-best-practices-checklist.md` sections 11–12.

## Immediate open items
The harness has **not been run since Sept 14**. Since then the pipeline changed twice: the model default moved to Claude Haiku 4.5, and every module was renamed to the `step0N_` scheme. The rename updated this harness's import and the file compiles, but no run has confirmed it executes end to end — so the first useful action is simply running it again and comparing against the Sept 14 record, which is exactly the comparison the archived results exist to support.

Worth noting what a re-run would and would not reveal: the query embedding cache is keyed on the HyDE model id, so the Haiku 4.5 switch will invalidate the cached entries for any question embedded under `hyde` mode and force genuine re-embedding. If the transform mode still resolves to `none` — as it has in every recorded run because of the persistent Windows environment variable — those entries will instead collide with the existing `none` keys and be served from cache, and the run will tell you nothing new about the model change at all.
