# Coincidence Labs take-home assessment: Multi-Document Conflict Resolution RAG Pipeline

## Quick Start

**Prerequisites:** Python 3.11+, an OpenAI API key

```bash
# Install dependencies
uv pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env with your OpenAI API key

# Run a single query
py src/cli.py --query "What is the IC50 of NVX-0228?"

# Run all 5 evaluation queries
py run_eval.py

# Run tests
py -m pytest tests/ -v
```

## Architecture Overview

```mermaid
flowchart TD
    A[Query] --> B[Router<br/>LLM classifies query and produces a structured QueryPlan]
    B --> C[Hierarchical Retrieval<br/>Rank papers first, then select chunks]
    C --> D[Claim Extraction<br/>Per-chunk structured AtomicClaim extraction]
    D --> E[Conflict Classification<br/>8-status taxonomy and pairwise comparison]

    E -->|No conflicts| F[Synthesis<br/>Validated narrative with mandatory sections and citations]
    E -->|Conflicts found| G[Adaptive Retrieval<br/>Second pass with follow-up queries]
    G --> H[Re-extract + Re-classify]
    H --> E
```

## Pipeline Stages

### 1. Query Router (`src/router.py`)

The router uses an LLM call to classify the incoming query and produce a structured `QueryPlan`. This plan parameterizes every downstream stage: it specifies which paper sections to prefer, what properties to look for, what units to expect, and what follow-up queries to use if conflicts arise.

**Why structured planning:** A single upfront LLM call is cheaper and more reliable than embedding implicit assumptions into each stage. The QueryPlan gives the pipeline explicit "knobs" -- preferred sections, focus entities, disallowed targets -- that make retrieval and extraction query-aware without per-stage prompt engineering.

### 2. Hierarchical Retrieval (`src/retrieval.py`, `src/embeddings.py`)

Retrieval happens in two tiers: first rank papers by summary-level similarity, then select chunks within the top papers. Scoring blends dense (cosine) similarity, lexical overlap, and section-prior bonuses. A diversity constraint (`min_distinct_papers=3`) guarantees multi-paper coverage.

**Why hierarchical:** Flat chunk retrieval over all papers tends toward single-paper dominance -- the paper with the most on-topic chunks wins every slot. Ranking papers first, then sampling chunks within each, ensures the synthesis has cross-paper evidence even when one paper is a closer lexical match.

**Why hybrid scoring:** Dense embeddings handle semantic similarity well but miss exact terms (drug names, assay identifiers). Lexical scoring catches those. Section priors let the QueryPlan push retrieval toward Methods vs. Results depending on the query type.

### 3. Claim Extraction (`src/extractor.py`)

Each retrieved chunk is sent through an LLM call that extracts structured `AtomicClaim` objects: a property, value, units, paper ID, and claim type. Claims are filtered against the QueryPlan's focus entities and disallowed targets.

**Why per-chunk extraction:** Batch extraction (sending all chunks at once) risks the LLM conflating information across chunks. Per-chunk extraction keeps provenance clean -- every claim maps to exactly one source chunk. The structured output also enables principled comparison: "12 nM" vs "8.5 nM" can be compared programmatically rather than relying on free-text overlap.

### 4. Conflict Classification (`src/conflicts.py`)

Claims are first canonicalized into deterministic semantic grouping keys, then compared within each group. This avoids brittle exact-string matching such as treating `ORR (AML)` and `ORR (AML patients)` as different endpoints.

Each comparison receives one of 8 conflict statuses:

| Status | Meaning |
|---|---|
| `direct_conflict` | Same property, incompatible values from different papers |
| `agreement` | Claims are materially consistent |
| `complementary_evidence` | Claims add scope or context without contradiction |
| `methodological_variation` | Different assay conditions explain the difference |
| `temporal_update` | Later or follow-up readouts update earlier findings |
| `different_population` | Differences are explained by cohort, phase, species, or disease population |
| `incomparable_measurement` | Related but different measurement types cannot be directly compared |
| `insufficient_evidence` | Not enough data to classify |

**Why semantic grouping plus 8 statuses:** A binary conflict/no-conflict label loses critical nuance, and raw `property_name` matching misses real comparisons entirely. Deterministic grouping collapses semantically equivalent claims into the same comparison set, while the taxonomy preserves the difference between true contradiction, population mismatch, methodological variation, and merely complementary evidence.

### 5. Adaptive Retrieval (`src/cli.py:328-475`)

After conflict classification, the pipeline deterministically checks the conflict state. It triggers a second retrieval pass when any group is a `direct_conflict`, or when a `methodological_variation` / `insufficient_evidence` group still has low resolution confidence. Follow-up queries come from the QueryPlan's adaptive templates plus any model-suggested follow-up terms.

**This is the core "behavior change" requirement:** the system's retrieval strategy changes based on the conflict state it discovers. A query that finds no qualifying conflicts runs a single retrieval pass. A query that discovers a hard contradiction or low-confidence unresolved disagreement automatically fetches additional evidence to strengthen or resolve the comparison.

See `outputs/example_adaptive_retrieval/trace.json` for a real trace where the IC50 query triggered adaptive retrieval after discovering conflicting potency values.

### 6. Synthesis (`src/synthesize.py`)

The synthesizer produces a validated markdown narrative with mandatory sections (Evidence From Multiple Papers, Conflicts and How to Interpret Them) and inline citations. Citations are checked against the actual retrieved evidence to prevent hallucinated references.

**Why validated output:** Unconstrained LLM output tends to omit conflict discussion or fabricate paper references. Mandatory sections ensure conflicts are surfaced. Citation validation ensures every `[Paper X]` reference maps to an actual retrieved chunk.

## Context Management Strategy

The pipeline progressively narrows context at each stage:

1. **Full corpus:** ~40+ chunks across 5 papers
2. **Paper ranking:** top 4 papers by summary similarity
3. **Chunk selection:** 8 chunks with diversity constraint (min 3 papers)
4. **Claim extraction:** structured claims (typically 8-15 per query)
5. **Conflict classification:** grouped into conflict sets
6. **Synthesis prompt:** claims + conflict groups + selected chunks

This means the final LLM call receives structured claims and conflict analyses rather than raw text -- a much more token-efficient representation that also makes the synthesis more faithful to the evidence.

## Trade-offs

**Pipeline architecture vs. multi-agent:** A pipeline is deterministic and debuggable -- every stage produces a JSON artifact you can inspect. Multi-agent systems can be more flexible but are harder to trace and reproduce. For an assessment where reviewers need to understand what happened, traceability wins.

**OpenAI embeddings vs. local models:** OpenAI's `text-embedding-3-small` is higher quality than similarly-sized local models and avoids GPU dependencies. The trade-off is API cost and latency, but for a 5-paper corpus this is negligible.

**Per-chunk extraction vs. batch:** Per-chunk is more expensive (one LLM call per chunk vs. one total) but preserves clean provenance. For conflict detection, knowing exactly which chunk produced which claim is essential.

**8-status taxonomy vs. binary:** More complex to implement and prompt for, but produces dramatically better synthesis. The status directly controls what language the synthesizer uses to describe each disagreement.

## Evaluation Snapshot

Based on the checked-in outputs in `outputs/eval_runs/`, the current system performance across the
5 required queries is:

| Query | Current Outcome | Main Strength | Main Limitation |
|---|---|---|---|
| IC50 | Excellent | Adaptive retrieval recovers the missing comparative paper and the system reports the full BRD4-BD1 range with correct IC50 vs Kd separation | Minor residual singleton noise |
| Mechanism | Good / Very Good | The competitive-vs-allosteric binding-mode disagreement is now surfaced as a formal `direct_conflict` | A few low-signal mechanism singletons remain outside the main conflict group |
| Resistance | Adequate | The BRD4 phosphorylation story is now grouped and summarized coherently in synthesis | Structured grouping is still too broad and classification remains too soft |
| Toxicity | Good | Thrombocytopenia is formalized as a cross-paper comparison and the answer integrates human and preclinical evidence well | Adverse-event normalization is still somewhat fragmented |
| Trials | Adequate | Trial IDs, phases, enrollment, and major cohorts are recovered well | ORR normalization is still the weakest area, so some efficacy comparisons do not surface formally |

## Areas For Improvement

Given more time, I would focus on three things:

1. **Trial efficacy normalization:** collapse ORR variants more aggressively across disease/cohort
   wording so AML and DLBCL efficacy comparisons surface as formal conflict groups.
2. **Resistance bucket precision:** separate prevalence, temporal progression, mechanistic effect,
   and therapeutic implication into cleaner comparison families.
3. **Toxicity event normalization polish:** reduce redundant thrombocytopenia-related singleton
   variants so the structured conflict layer matches the quality of the final narrative answer.

These are second-order issues. The original primary failure mode -- grouping by brittle raw property
labels instead of comparison-ready semantic keys -- has already been addressed.


All pipeline logic (routing, retrieval, extraction, conflict classification, synthesis, tracing) is built from scratch.

## Example: Adaptive Retrieval in Action

The directory `outputs/example_adaptive_retrieval/` contains a complete trace of the IC50 query. Looking at `trace.json`, the pipeline steps are:

1. `query_received` -- query enters the system
2. `query_planned` -- router classifies it as a potency query
3. `papers_ranked` -- top papers selected by summary similarity
4. `chunks_selected_initial` -- first retrieval pass selects 8 chunks
5. `claims_extracted` -- structured claims pulled from each chunk
6. `conflicts_grouped` -- conflicting IC50 values detected across papers
7. **`adaptive_retrieval_started`** -- conflict state triggers a second retrieval pass
8. `chunks_selected_followup` -- additional chunks retrieved with conflict-aware queries
9. `final_synthesis_generated` -- synthesis incorporates both passes

Steps 7-8 only happen because the pipeline discovered conflicts in step 6. For queries like "What is the mechanism of action?" where papers largely agree, the pipeline skips adaptive retrieval entirely. This is the conflict-driven behavior change: the system's retrieval depth adapts to the agreement level of the evidence it finds.

## License

This project is licensed under the [MIT License](LICENSE).
