# Production Architecture Strategy — Managed vs. Custom, End to End

*Architectural overview, Sept 18. Deliberately no implementation detail — this is about where the boundaries sit and why, not what changes in which file.*

*Revised Sept 26 against the prototype's current state: status notes on the retrieval differentiators, candidate granularity, the store-selection consequence of the queryability criterion, and preconditions for the baseline test.*

## Problem statement
Every stage of this RAG system was built by hand: chunking, embedding, indexing, hybrid retrieval, reranking, query transformation, grounded generation, and an HTTP interface. That was the correct choice for a learning project — the mechanics only become real once you've built them and watched them fail — but it leaves an unanswered question that gets more expensive the longer it goes unasked: **which of these pieces should exist at all in a production system?**

The hand-built stages are not one category of thing. Some of them are identical in every RAG system ever built and carry no product value whatsoever — nobody was ever chosen over a competitor because their embedding pipeline was hand-rolled. Others encode specific decisions about *this* corpus, *these* query shapes, and *these* observed failure modes, and are exactly where retrieval quality is won or lost. Treating both categories the same way produces one of two bad outcomes:

1. **Ship the prototype as-is** — and inherit every gap this project already documented for itself in `vector-store-strategies.md`: no durability, no incremental updates when a document changes, metadata filtering only as a workaround, no service layer, no horizontal scaling. Months of undifferentiated work stand between here and production, none of it visible to anyone using the system.
2. **Replace everything with a managed service** — and silently discard the retrieval behaviour that was deliberately designed and, in several cases, measured: the fusion of two independent signals, the query transformation that targets a real measured scoring gap, the relevance threshold calibrated against this corpus's own scores, the two-layer refusal contract.

Both are wrong for the same reason: they apply one answer to two different questions.

## Solution
Split the system at the point where value stops being generic. **Managed infrastructure owns everything up to and including where the chunks live. Custom logic owns everything about which chunks win and what gets said about them.**

That single sentence is the architecture. The rest of this document is why the line falls there, stage by stage, and what it costs.

## Landscape — three architectural postures

**Fully managed.** One call: question in, cited answer out. The provider owns parsing, chunking, embedding, the vector store, hybrid search, reranking, generation, and citation assembly. Lowest operational burden by a wide margin, and genuinely the right answer for most teams shipping most RAG features — the honest baseline against which anything else must justify itself. What you give up is the interior: retrieval becomes a black box with a small number of configuration knobs. When retrieval is subtly wrong rather than obviously broken, you have much less to inspect and far fewer places to intervene. This project already owns a concrete instance of that failure class — the reproducible `docker-02` miss, where the correct chunk never surfaced despite every mitigation in place — and where the final relevance filter then removed every remaining candidate, so the query returned nothing at all. Diagnosing that required seeing fusion order, individual rerank scores, and the generated hypothetical passage. A black box would have surfaced the same wrong answer with nothing to look at.

**Fully custom, hardened for production.** Total control and total inspectability, at the cost of owning an enormous amount of infrastructure that produces nothing perceptible: durability and backup, incremental index updates as source documents change, a real service layer, horizontal scaling, and document parsing for formats beyond clean text. This project's own FAISS-gaps writeup is, read from the right angle, a feature list for a product AWS already sells. Building it is a serious engineering programme justified only by requirements this project does not have — hard multi-cloud portability, an unusual scale profile, or retrieval mechanics no vendor supports at any price.

**Split at the retrieval boundary — chosen.** Managed ingestion and storage; custom retrieval and generation on top. Neither extreme's failure mode: the undifferentiated infrastructure is someone else's operational problem, and the parts that determine answer quality remain inspectable and tunable.

## The architecture, stage by stage

### Ingestion — managed
Parsing, chunking, embedding, and writing to the index. Every RAG system performs these four operations in this order, and the difficulty in all four is operational rather than intellectual: keeping the index consistent as source documents change, handling the long tail of document formats, and scaling ingestion without hand-holding.

Two things make this an easier call than it first appears. First, managed **hierarchical chunking approximates the parent/child decomposition this project built by hand** — matching a small unit for retrieval precision, returning a larger unit for generation context. Adopting managed ingestion therefore keeps the *shape* of the retrieval design that was chosen after deliberation, but not its structure awareness: the managed strategy splits on token counts, while the hand-built chunker splits on document structure and carries header breadcrumbs into every chunk. The shape survives; the structure awareness does not.

Second, **parsing is a straight gain, not a trade.** This corpus is clean markdown, so parsing has never actually been exercised here — the hardest input this pipeline has ever faced is a nested heading. Real production corpora are PDFs, scans, tables, and mixed layouts, and that is precisely where managed parsing (including generative extraction for multimodal content) earns its cost. This project has no equivalent capability and building one is not a good use of its time.

The real cost to name honestly: **chunking becomes a configuration choice among a fixed set of strategies rather than arbitrary code.** The specific behaviours built here — header breadcrumbs, sibling merging, code-fence safety, the soft token budget — do not survive as-is. Breadcrumbs matter most of the four: they inject section context into every chunk, and the evaluation harness scores hits at header level, so losing them affects both retrieval quality and whether managed results can be scored against the existing labels at all. Whether that matters is an empirical question, not a philosophical one, and this project is unusually well placed to answer it because it has a retrieval evaluation harness. The question is not "was that code good" but "does its absence move Hit Rate and MRR."

### Storage — managed
The least contested stage. Durability, CRUD as documents change, first-class metadata filtering, a service layer, and horizontal scaling are all solved by any real vector store and all absent from a local index file. Metadata filtering in particular stops being a workaround built out of side files and becomes a native query capability — which matters more than it sounds, because per-user or per-tenant access control at retrieval time is built on exactly that primitive.

One architectural constraint follows from the custom retrieval layer above it, and it is important enough to state at the architecture level rather than leaving it to implementation: **the managed store must be one that can be queried directly, not only through a top-K retrieval endpoint.** Lexical retrieval depends on corpus-wide term statistics, which cannot be reconstructed from a result set that has already been narrowed by vector similarity. A retrieval API that only ever returns the top results is sufficient for the semantic leg and structurally insufficient for the lexical one. This rules out treating the store as an opaque endpoint, and it should be a selection criterion when the store is chosen — not a discovery made later.

Applied to the current shortlist, the criterion is close to decisive rather than merely relevant. A store with no lexical capability (S3 Vectors) can satisfy it only by maintaining a separate lexical index, which needs its own copy of the chunk text — a second ingestion path that partially undoes the decision to hand ingestion to a managed service. A store with native lexical search (OpenSearch Serverless) satisfies it directly, at a markedly higher always-on cost floor. The criterion therefore most likely selects the more expensive store; that trade should be made knowingly, against current pricing, rather than discovered.

### Retrieval — custom
This is the crux, and the stage where the recommendation is least obvious and most worth defending. Three concrete capability differences, not preferences:

**Fusion is a toggle, not a design.** Managed hybrid search is a mode you switch on, combining lexical and semantic matching internally on the provider's terms. The custom layer fuses two independent full-corpus signals with explicit, adjustable weighting and an inspectable intermediate ranking. That difference only matters if the fusion is actually tuned — but it is a genuine capability gap, not a stylistic one.

*Current status: not yet exercised.* Fusion today is plain reciprocal rank fusion with the default constant and no per-signal weighting. By the condition just stated, this is a potential differentiator, not a current one.

**Query transformation solves a different problem than the managed equivalent.** Managed query transformation addresses decomposition: splitting a multi-part question into sub-questions. This project explicitly evaluated decomposition and determined its corpus doesn't need it — the queries are single-intent lookups. The transformation this project *does* use addresses the failure it actually measured: a paraphrased question scoring far weaker against its own correct chunk than a keyword-shaped one. Those are different techniques aimed at different failure modes, and the managed offering covers the one this system doesn't have.

*Current status: unverified.* The hypothetical-passage transformation has not yet been observed firing with the current generation model. Until it has been seen running and its effect measured, it is a design intent, not evidence.

**Thresholds are corpus-specific.** The relevance cutoff that prevents weak matches from reaching generation was calibrated against this corpus's observed score distribution, after a real incident where fixed top-K padding fed irrelevant chunks forward. That calibration is data-dependent and belongs with the retrieval logic, not in a provider's defaults.

*Current status: implicated in the known miss.* The cutoff currently sits at a score of 0.0, was set against a corpus of roughly six parent chunks, and is what removed every candidate in the `docker-02` case. Owning the threshold is still the right home for this logic, and inspectability is exactly how that cause was identified — but as calibrated today it is a liability rather than a demonstrated strength, and any real corpus will require recalibrating it.

The architectural shape that results: **retrieval reads from the managed store rather than owning it.** It consumes two access paths — a per-query retrieval interface for the semantic leg, and direct store access for the lexical leg's corpus-wide statistics — then applies fusion, reranking, thresholding, and parent promotion. Most of the logic is unchanged and only its data source moves — with one exception that is architectural rather than incidental.

**Candidate granularity must be chosen, not inherited.** The custom pipeline fuses, reranks, and thresholds *child* chunks and only then promotes to parents. A managed hierarchical retrieval interface searches children but returns parents, so child-level candidates are not what it hands back. Two options follow. Either rerank and threshold at parent level — which changes what the reranker sees, and for a small local cross-encoder whose input limit is below the parent size means silent truncation — or keep child-level access by querying the store's index directly, which makes the retrieval layer depend on the provider's internal index layout. That layout is provider-shaped and not obviously a stable contract; it must be verified before it is relied on. Either way, parent promotion does not simply move with the data source; it becomes a decision about where the boundary cuts.

### Reranking — deliberately either
Architecturally this stage is a pluggable component with a stable contract: candidates in, scored candidates out. This project already built it as a dual-backend dispatch behind one interface, which was good design for reasons that were not obvious at the time and pay off precisely here — managed or self-hosted reranking becomes a configuration decision rather than an architectural one. One qualification: the contract is only interchangeable if candidates arrive at a consistent granularity (see *Candidate granularity* above). A backend sized for short child chunks is not a drop-in reranker for full parents.

Worth recording as a governance lesson rather than a technical one: the managed reranker is currently blocked on this account by an organisation-level policy that sits above IAM and cannot be worked around by permissions. That is a real and generalisable argument for keeping this stage pluggable. A managed capability you are administratively forbidden from calling is, architecturally, a capability you do not have — and the systems that survive that discovery are the ones that kept a seam there.

### Generation — custom
The grounding contract is product behaviour, not infrastructure: answer only from the provided sources, cite inline, and emit a detectable refusal when the sources don't cover the question. Managed generation offers prompt customisation, but the mechanism *around* the prompt is application logic — validating citations against the real source list, surfacing invalid ones rather than silently correcting them, and distinguishing "retrieval found nothing" from "the model declined to answer," which are different diagnoses with different fixes.

This is also the layer where verification eventually attaches. The known and documented weakness of prompted refusal is that it depends on the model choosing to comply; the structural fix is an independent faithfulness check over the generated answer and its sources. That check belongs here, above the managed boundary, and its future existence is an argument for keeping this layer owned.

### Serving — thin by design
The HTTP layer already treats retrieval and generation as opaque. That is what makes the whole split viable: the interface contract doesn't know or care whether chunks came from a local index or a managed store, so the boundary can move underneath it without touching it.

## What this architecture costs
Stated plainly, because a recommendation without its costs is marketing:

- **Vendor coupling on the ingestion side.** Parsing, chunking, embedding, and storage become provider-shaped. The retrieval and generation layers stay portable, which bounds the exposure but does not eliminate it.
- **Chunking becomes configuration.** Fine-grained chunking behaviour — header breadcrumbs above all — is traded for not maintaining a chunker. Measurable, and worth measuring before accepting.
- **A consistency surface appears.** When one process owned every stage, the index could not disagree with the pipeline's expectations. With managed ingestion, the shape of what lands in the store is determined elsewhere, and the custom retrieval layer must tolerate that rather than assume it. The sharpest instance is candidate granularity: if the retrieval layer reads child chunks straight from the store's index, it depends on an internal layout the provider controls.
- **The queryability criterion likely forces the more expensive store.** Direct lexical access rules out the cheapest option unless a separate lexical index — and a second ingestion path — is maintained alongside it.
- **Debugging changes character.** Ingestion problems stop being something you step through and become something you infer from the outside, or raise with a provider. This is a real reduction in diagnostic power over the stage being handed away — accepted because that stage is also the one least likely to need diagnosis.

## What's deferred
Deployment topology, observability and tracing, access control at retrieval time (genuinely architectural, and built on the metadata filtering that managed storage provides), cost modelling at realistic volume, and continuous evaluation in production. Each is a real decision; none changes the boundary this document draws, which is why they can wait.

## The open question this architecture must answer
The uncomfortable one, recorded deliberately: **the argument for keeping a custom retrieval layer is currently reasoning, not evidence.** Every capability difference named above is real, but "real difference" and "difference that improves answers on this corpus" are not the same claim, and only the second one justifies maintaining code forever. The position is weaker than that, in fact: of the three retrieval mechanisms offered as differentiators, two are not yet shown working (fusion untuned, the query transformation never observed firing) and the third was implicated in the one recorded miss. The argument is reasoning about mechanisms that have not themselves been demonstrated.

This project is unusually well positioned to settle it rather than argue it, because it already has a retrieval evaluation harness and a labelled question set. The honest version of this recommendation therefore includes its own test: **before committing to maintain a custom retrieval layer, run the existing evaluation set against a fully managed configuration as a baseline.** If managed retrieval matches the custom pipeline's Hit Rate and MRR on this corpus, the custom layer is craftsmanship rather than engineering, and the correct architecture collapses to the fully managed posture for everything except the generation contract.

### Preconditions for the baseline test
Run against the current evaluation set, this test cannot discriminate. With eleven questions over roughly six parent chunks, top-3 retrieval already covers about half the corpus, and a single question moves Hit Rate by about nine points; a tie is the expected outcome and would prove nothing. For the result to carry the weight placed on it above:

- **A corpus large and messy enough for retrieval to fail** — enough documents that three returned parents are a small fraction of the whole.
- **Roughly 40–50 labelled questions**, weighted toward paraphrased and cross-section queries, where the two pipelines are most likely to differ.
- **The threshold confound removed** — fix the cutoff, or report the custom pipeline with and without it, so the `docker-02` miss is not scored as a managed win for a reason unrelated to ranking quality.
- **The query transformation confirmed running**, and the custom pipeline measured with it on and off, so its contribution is isolated rather than assumed.
- **One scoring basis for both** — an explicit mapping from managed results to the existing header-level labels, so both configurations are graded identically.
- **A precisely defined managed baseline** — including managed hybrid search where the store supports it, not vector-only retrieval, so the comparison is against the strongest managed configuration rather than a strawman.

Hit Rate and MRR measure retrieval, not answers. The standard this section sets — differences that improve *answers* — ultimately needs the faithfulness check described under Generation; the retrieval comparison is a necessary first step, not the final word. On the current evaluation set, a tie is inconclusive, not a verdict.

That test has not been run. Until it is, the architecture above is the well-reasoned default — not a validated conclusion, and it should not be described as one.
