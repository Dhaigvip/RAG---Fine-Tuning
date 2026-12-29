# Retrieval Concepts — HNSW & Hybrid Search, Explained

## HNSW (Hierarchical Navigable Small World)
The algorithm nearly every vector database uses for fast similarity search at scale (OpenSearch's k-NN plugin, FAISS's `IndexHNSWFlat`, Pinecone, etc.).

**Problem it solves**: comparing a query against *every* stored vector (brute force — what our FAISS `IndexFlatIP` does) is fine at small scale but scales linearly with data size — slow once you have millions of vectors.

**Core idea**: build a graph connecting each vector to a handful of "nearby" neighbors, then *navigate* toward the query instead of scanning everything. Start anywhere, repeatedly hop to whichever connected neighbor is closer to the query, stop when no neighbor helps. You get a very good (not guaranteed perfect) answer having touched only a small fraction of all vectors.

**"Hierarchical"**: multiple stacked graph layers, like zoom levels on a map. Top layer: few nodes, long-range connections (jump far fast). Lower layers: more nodes, short-range connections (fine detail). Search starts at the sparse top layer, narrows down fast, then descends layer by layer refining — continent → country → city → street, instead of checking every address on Earth.

**Tradeoff**: approximate, not exact — the greedy hop strategy can occasionally settle for the 2nd-best match instead of the true best. In exchange, search time scales with the *log* of data size instead of the size itself.

**Key parameters** (come up when configuring HNSW in OpenSearch or FAISS): `M` (connections per node — more = more accurate, more memory), `ef_construction` (how thorough the graph-building search is), `ef_search` (how thorough the query-time search is — higher = more accurate, slower).

## BM25 and hybrid search
# BM25 Keyword Search — Reference

## What BM25 is
A **scoring formula** for keyword search, not a database. Given a question and a set of texts, it gives each text a number for how well its words match the question's words. It is the modern standard for full-text search (Elasticsearch, OpenSearch and Lucene use it by default).

It only matches **literal words**. It has no idea that "undo" and "revert" mean the same thing.

## How the score works
For every word in the question, and for every chunk, BM25 weighs three things:

- **Term frequency** — how often the word appears in the chunk. More is better, with diminishing returns (10 mentions is not 10x better than 1).
- **Rarity (IDF)** — how few chunks contain the word. A word in 1 of 14 chunks counts a lot; a word like `the` in 12 of 14 counts almost nothing.
- **Length normalization** — a match in a short chunk counts more than the same match in a long one.

The per-word scores are added up. A chunk with none of the question's words scores 0.

## BM25 is a scorer, an inverted index is the storage
- `BM25Okapi` in our code is an in-memory Python object. It is rebuilt from the chunk text on **every query**. Nothing is stored. This is fine for a few dozen chunks.
- At scale, a search engine keeps an **inverted index**: a stored table of `word -> chunks containing it, and how often`. That is what makes BM25 fast over millions of chunks. Lucene-based engines do this; SQLite FTS5 also has a built-in `bm25()` function.

## How we use it (`step04_hybrid_search.py`)
`bm25_rank()` lowercases each **child** chunk's text, splits it on spaces, builds `BM25Okapi`, scores the question's words, and returns child indices best-first. That ranked list is one of the two lists merged by RRF; the other comes from vector search.

```python
tokenized_corpus = [c["text"].lower().split() for c in metadata]
bm25 = BM25Okapi(tokenized_corpus)
scores = bm25.get_scores(query.lower().split())
return list(np.argsort(scores)[::-1])
```

- **It gets the raw question.** HyDE (the generated hypothetical answer) is used only for the vector leg. See `query-transformation-strategies.md`.
- **It searches children, not parents.** Children are the matching unit for both legs, so the two ranked lists contain the same items and RRF can merge them. Parents are only looked up afterwards (`promote_to_parents`).
- **The breadcrumb is searchable.** Each child's text starts with its heading path, so section titles count as matching words.

## Why not run BM25 on the parent store
- The parent store is a key-value lookup by `parent_id`. It has no word index, so it cannot answer "which chunks contain this word".
- Parents are long (up to 700 tokens). A long chunk matches many questions loosely, and length normalization lowers its score, so strong matches get diluted.
- The vector leg ranks children. RRF merges ranked lists of the same items, so BM25 on parents would need an extra step mapping children up to parents before fusing.
- A parent-level hybrid (BM25 on parents, vectors mapped up to parents, fused at parent level) is a legitimate alternative design. It is not what this prototype does.

## Where it helps and where it fails (our 14 children, 11 eval questions)
Position of the first chunk from the correct note, from a read-only run with the cached HyDE query vectors (BM25 computed with the standard Okapi formula):

| Question | BM25 | Vector | After RRF |
|---|---|---|---|
| 9 of 11 questions | 1 | 1 | 1 |
| docker-02 | 2 (top hit is a wrong note) | 1 | 1 |
| git-stash-01 | 8 | 1 | 3 |

- On most questions the question shares words with the right note, so BM25 and vector agree.
- On **git-stash-01** the question's words differ from the note's wording. BM25 buries the right note at rank 8, vector search has it at rank 1, and RRF lands it at rank 3 because two other chunks rank well in both lists.
- BM25 is blind to paraphrase. That is the gap vector search fills, and the reason both legs exist.

## Known weaknesses in our tokenizer
- **Splitting on spaces only.** `dockerfile?` does not match `Dockerfile`, and `containers` does not match `container`. Punctuation stays attached to words.
- **No stemming and no stop-word handling.**
- Fixes if it matters: strip punctuation, add a stemmer, or hand BM25 to a search engine whose analyzers do this.
- Rebuilding the index on every query is the other scaling limit; move to a persistent index once the corpus grows.

## In production
- Use an engine that does BM25 and vector search in one place and ships analyzers (OpenSearch, Elasticsearch, Qdrant, Weaviate, Postgres full-text plus pgvector). Some include RRF.
- Managed Knowledge Bases expose hybrid search as a setting on supported stores; check which store you use.
- A vector-only store such as a plain Chroma collection needs a separate keyword leg, or a move to a store with hybrid search.
- RRF with k=60 is the usual default.

**Mechanism**: scores a document higher when a query term appears more often in it (term frequency, with diminishing returns — 20 occurrences isn't 20x more relevant than 1), weighted by how rare that term is across the whole corpus (inverse document frequency — "the" barely matters, a specific term like `kubectl` matters a lot), normalized for document length (a short doc mentioning the term once is weighted more than a long doc doing the same).

**Why it matters alongside vector search**: embeddings are excellent at *meaning* (paraphrase, synonyms) but can blur exact tokens that don't carry rich standalone meaning — error codes, names, acronyms, specific commands. BM25 nails those via literal matching. Neither approach alone is reliably good at both jobs.

**Hybrid search**: run the same query through both BM25 and vector similarity, get two ranked lists, merge via **Reciprocal Rank Fusion (RRF)** — for each document, `1/(rank_in_BM25 + k) + 1/(rank_in_vector + k)` (k commonly 60), summed. Documents ranking well in *both* lists rise to the top; documents in only one list still get partial credit. RRF is used specifically because raw BM25 scores and raw cosine similarity scores live on incomparable scales — ranks are always comparable, raw scores usually aren't.

**Concrete example from our own test notes**: query `"git tag"` — strong BM25 match (exact term in `note4-many-small.md`), possibly weaker vector match (short, generic word). Query `"how do I undo my last commit"` — weak BM25 match (no shared vocabulary with the notes' actual wording), strong vector match (the concept is there even without matching words). Pure vector search (what we're using right now via FAISS) catches the second case but may under-rank the first — the exact gap hybrid search closes.
