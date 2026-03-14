from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from config import AppConfig
from conflicts import ConflictClassifier, build_singleton_observations
from claim_semantics import canonicalize_claims
from corpus import load_normalized_corpus
from embeddings import OpenAIEmbedder, build_embedded_corpus, build_faiss_index
from extractor import ClaimExtractor
from relevance import filter_claims_for_query
from retrieval import (
    DENSE_WEIGHT,
    LEXICAL_WEIGHT,
    SECTION_WEIGHT,
    build_retrieval_queries,
    hierarchical_select_chunks,
    rank_papers,
)
from router import QueryRouter
from schema import (
    AnswerPackage,
    ClaimExtractionBatch,
    ConflictGroup,
    ConflictStatus,
    QueryClaimsArtifact,
    QueryConflictsArtifact,
    QuerySynthesisArtifact,
    QuerySingletonsArtifact,
    RetrievedEvidence,
    TraceEvent,
    EmbeddedCorpus,
    NormalizedChunk,
    PaperSummary,
)
from synthesize import Synthesizer
from trace import TraceWriter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build normalized paper chunks and in-memory embeddings.")
    parser.add_argument("--data-dir", default="data", help="Directory containing paper JSON files.")
    parser.add_argument("--output-dir", default="outputs", help="Directory where artifacts will be written.")
    parser.add_argument("--env-file", default=".env", help="Path to the .env file containing OPENAI_API_KEY.")
    parser.add_argument("--query", help="Optional query to run against the current embedded corpus.")
    parser.add_argument("--top-papers", type=int, default=4, help="Number of paper summaries to keep for hierarchical ranking.")
    parser.add_argument("--top-chunks", type=int, default=8, help="Number of chunks to return from the selected papers.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild normalized and embedding artifacts even if cached outputs already exist.")
    return parser


def run_pipeline(
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    embedder: OpenAIEmbedder | None = None,
    embedding_model: str | None = None,
    env_file: str | Path = ".env",
    reuse_existing: bool = True,
) -> dict[str, object]:
    manifest, _ = _build_pipeline_artifacts(
        data_dir=data_dir,
        output_dir=output_dir,
        embedder=embedder,
        embedding_model=embedding_model,
        env_file=env_file,
        reuse_existing=reuse_existing,
    )
    return manifest


def _build_pipeline_artifacts(
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    embedder: OpenAIEmbedder | None = None,
    embedding_model: str | None = None,
    env_file: str | Path = ".env",
    reuse_existing: bool = True,
) -> tuple[dict[str, object], object]:
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if reuse_existing and _pipeline_artifacts_exist(output_path):
        embedded = _load_embedded_corpus_from_artifacts(output_path)
        manifest = _load_cached_manifest(output_path, data_path=data_path, embedding_model=embedding_model)
        return manifest, embedded

    corpus = load_normalized_corpus(data_path)
    if embedder is None:
        config = AppConfig.from_env(env_file)
        embedder = OpenAIEmbedder.from_config(config)
        embedding_model = config.models.embedding
    elif embedding_model is None:
        embedding_model = embedder.model

    embedded = build_embedded_corpus(
        chunks=corpus.chunks,
        paper_summaries=corpus.paper_summaries,
        embedder=embedder,
    )

    _write_jsonl(output_path / "normalized_chunks.jsonl", embedded.chunks)
    _write_jsonl(output_path / "paper_summaries.jsonl", embedded.paper_summaries)
    _write_embeddings(output_path / "embeddings.npz", embedded)

    manifest = _build_manifest(
        data_path=data_path,
        output_path=output_path,
        embedding_model=embedding_model,
        embedded=embedded,
    )
    (output_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest, embedded


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    manifest, embedded = _build_pipeline_artifacts(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        env_file=args.env_file,
        reuse_existing=not args.force_rebuild,
    )
    payload: dict[str, object] = {"manifest": manifest}
    if args.query:
        config = AppConfig.from_env(args.env_file)
        query_result = run_query(
            embedded=embedded,
            embedder=OpenAIEmbedder.from_config(config),
            router=QueryRouter.from_config(config),
            extractor=ClaimExtractor.from_config(config),
            conflict_classifier=ConflictClassifier.from_config(config),
            synthesizer=Synthesizer.from_config(config),
            query=args.query,
            output_dir=args.output_dir,
            top_papers=args.top_papers,
            top_chunks=args.top_chunks,
        )
        payload["query_result"] = query_result
    print(json.dumps(payload, indent=2))
    return 0


def run_query(
    *,
    embedded,
    embedder: OpenAIEmbedder,
    router: QueryRouter,
    extractor: ClaimExtractor,
    conflict_classifier: ConflictClassifier,
    synthesizer: Synthesizer | None,
    query: str,
    output_dir: str | Path,
    top_papers: int = 4,
    top_chunks: int = 8,
    trace_writer: TraceWriter | None = None,
) -> dict[str, object]:
    trace_writer = trace_writer or TraceWriter(output_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    try:
        trace_writer.start("query_received")
        trace_writer.record(
            "query_received",
            inputs={"query": query, "top_papers": top_papers, "top_chunks": top_chunks},
            outputs={"status": "received"},
        )

        trace_writer.start("query_planned")
        query_plan = router.plan_query(query)
        retrieval_queries = build_retrieval_queries(
            query=query,
            follow_up_terms=query_plan.follow_up_terms,
            must_have_properties=query_plan.must_have_properties,
        )
        trace_writer.record(
            "query_planned",
            inputs={"query": query},
            outputs={
                "category": query_plan.category,
                "must_have_properties": query_plan.must_have_properties,
                "expected_units": query_plan.expected_units,
                "preferred_sections": query_plan.preferred_sections,
                "follow_up_terms": query_plan.follow_up_terms,
                "comparison_rules": query_plan.comparison_rules,
                "retrieval_queries": retrieval_queries,
                "retrieval_query_count": len(retrieval_queries),
            },
            model=getattr(router, "model", None),
        )

        trace_writer.start("papers_ranked")
        query_vectors = embedder.embed_texts(retrieval_queries)
        top_paper_results = rank_papers(
            queries=retrieval_queries,
            query_vectors=query_vectors,
            embedded=embedded,
            top_papers=top_papers,
        )
        top_paper_ids = [item["paper_id"] for item in top_paper_results]
        trace_writer.record(
            "papers_ranked",
            inputs={
                "retrieval_queries": retrieval_queries,
                "retrieval_query_count": len(retrieval_queries),
                "top_papers_requested": top_papers,
            },
            outputs={
                "top_paper_count": len(top_paper_results),
                "top_paper_ids": top_paper_ids,
                "top_paper_scores": [item["final_score"] for item in top_paper_results],
                "embedding_model": embedder.model,
                "selected_summary_ids": [item["summary_id"] for item in top_paper_results],
            },
            model=embedder.model,
        )

        trace_writer.start("chunks_selected_initial")
        top_chunk_results = hierarchical_select_chunks(
            queries=retrieval_queries,
            query_vectors=query_vectors,
            embedded=embedded,
            top_paper_results=top_paper_results,
            top_chunks=top_chunks,
            preferred_sections=query_plan.preferred_sections,
            must_have_properties=query_plan.must_have_properties,
            focus_entities=query_plan.focus_entities,
            disallowed_targets=query_plan.disallowed_targets,
        )
        selected_chunks = _selected_chunks_from_results(embedded=embedded, top_chunk_results=top_chunk_results)
        selected_chunk_ids = [chunk.chunk_id for chunk in selected_chunks]
        trace_writer.record(
            "chunks_selected_initial",
            inputs={"top_paper_ids": top_paper_ids, "top_chunks_requested": top_chunks},
            outputs={
                "selected_chunk_count": len(selected_chunks),
                "selected_chunk_ids": selected_chunk_ids,
                "selected_chunk_paper_ids": sorted({chunk.paper_id for chunk in selected_chunks}),
            },
        )

        trace_writer.start("claims_extracted")
        batches = [
            _coerce_claim_extraction_batch(batch)
            for batch in extractor.extract_chunks_claims(
                selected_chunks,
                query=query,
                query_plan=query_plan,
            )
        ]
        raw_claim_count = sum(len(batch.claims) for batch in batches)
        filtered_batches, dropped_claims = _filter_claim_batches(batches=batches, query_plan=query_plan)
        filtered_claims = [claim for batch in filtered_batches for claim in batch.claims]
        claims_artifact = QueryClaimsArtifact(
            query=query,
            extraction_model=extractor.model,
            selected_chunk_ids=selected_chunk_ids,
            batches=filtered_batches,
            claim_count=len(filtered_claims),
        )
        (output_path / "query_claims.json").write_text(
            json.dumps(claims_artifact.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        extracted_claims = filtered_claims
        trace_writer.record(
            "claims_extracted",
            inputs={"selected_chunk_ids": selected_chunk_ids, "selected_chunk_count": len(selected_chunks)},
            outputs={
                "batch_count": len(filtered_batches),
                "raw_claim_count": raw_claim_count,
                "claim_count": len(extracted_claims),
                "dropped_claim_count": len(dropped_claims),
                "claims_artifact": "query_claims.json",
            },
            model=extractor.model,
        )

        trace_writer.start("conflicts_grouped")
        conflicts = [
            _coerce_conflict_group(conflict)
            for conflict in conflict_classifier.classify_conflicts(extracted_claims)
        ]
        conflicts_artifact = QueryConflictsArtifact(
            query=query,
            classification_model=conflict_classifier.model,
            conflicts=conflicts,
            conflict_count=len(conflicts),
        )
        (output_path / "query_conflicts.json").write_text(
            json.dumps(conflicts_artifact.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        singleton_observations = build_singleton_observations(extracted_claims)
        singletons_artifact = QuerySingletonsArtifact(
            query=query,
            singletons=singleton_observations,
            singleton_count=len(singleton_observations),
        )
        (output_path / "query_singletons.json").write_text(
            json.dumps(singletons_artifact.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        needs_more_retrieval_conflict_count = sum(1 for conflict in conflicts if conflict.needs_more_retrieval)
        follow_up_query_count = sum(len(conflict.recommended_followup_queries) for conflict in conflicts)
        trace_writer.record(
            "conflicts_grouped",
            inputs={"claim_count": len(extracted_claims)},
            outputs={
                "conflict_count": len(conflicts),
                "singleton_count": len(singleton_observations),
                "needs_more_retrieval_conflict_count": needs_more_retrieval_conflict_count,
                "follow_up_query_count": follow_up_query_count,
                "conflicts_artifact": "query_conflicts.json",
                "singletons_artifact": "query_singletons.json",
            },
            model=conflict_classifier.model,
        )

        followup_chunk_ids: list[str] = []
        followup_triggered = False
        followup_queries = _build_followup_queries(conflicts=conflicts, query_plan=query_plan)
        if _should_trigger_adaptive_retrieval(conflicts) and followup_queries:
            followup_triggered = True
            trace_writer.start("adaptive_retrieval_started")
            trace_writer.record(
                "adaptive_retrieval_started",
                inputs={
                    "needs_more_retrieval_conflict_count": needs_more_retrieval_conflict_count,
                    "follow_up_query_count": len(followup_queries),
                },
                outputs={
                    "status": "triggered",
                    "follow_up_queries": followup_queries,
                },
            )

            trace_writer.start("chunks_selected_followup")
            followup_query_vectors = embedder.embed_texts(followup_queries)
            followup_paper_results = rank_papers(
                queries=followup_queries,
                query_vectors=followup_query_vectors,
                embedded=embedded,
                top_papers=top_papers,
            )
            followup_chunk_results = hierarchical_select_chunks(
                queries=followup_queries,
                query_vectors=followup_query_vectors,
                embedded=embedded,
                top_paper_results=followup_paper_results,
                top_chunks=min(4, max(top_chunks, 1)),
                preferred_sections=query_plan.preferred_sections,
                must_have_properties=query_plan.must_have_properties,
                focus_entities=query_plan.focus_entities,
                disallowed_targets=query_plan.disallowed_targets,
            )
            followup_chunk_results = [
                item for item in followup_chunk_results if item["chunk_id"] not in selected_chunk_ids
            ][:4]
            followup_chunks = _selected_chunks_from_results(
                embedded=embedded,
                top_chunk_results=followup_chunk_results,
            )
            followup_chunk_ids = [chunk.chunk_id for chunk in followup_chunks]

            if followup_chunks:
                claim_count_before_followup = len(extracted_claims)
                followup_batches = [
                    _coerce_claim_extraction_batch(batch)
                    for batch in extractor.extract_chunks_claims(
                        followup_chunks,
                        query=query,
                        query_plan=query_plan,
                    )
                ]
                raw_followup_claim_count = sum(len(batch.claims) for batch in followup_batches)
                filtered_followup_batches, dropped_followup_claims = _filter_claim_batches(
                    batches=followup_batches,
                    query_plan=query_plan,
                )
                batches = [*claims_artifact.batches, *filtered_followup_batches]
                extracted_claims = [claim for batch in batches for claim in batch.claims]
                raw_claim_count += raw_followup_claim_count
                dropped_claims.extend(dropped_followup_claims)
                selected_chunks = [*selected_chunks, *followup_chunks]
                selected_chunk_ids = [*selected_chunk_ids, *followup_chunk_ids]
                top_chunk_results = [*top_chunk_results, *followup_chunk_results]

                claims_artifact = QueryClaimsArtifact(
                    query=query,
                    extraction_model=extractor.model,
                    selected_chunk_ids=selected_chunk_ids,
                    batches=batches,
                    claim_count=len(extracted_claims),
                )
                (output_path / "query_claims.json").write_text(
                    json.dumps(claims_artifact.model_dump(mode="json"), indent=2),
                    encoding="utf-8",
                )

                conflicts = [
                    _coerce_conflict_group(conflict)
                    for conflict in conflict_classifier.classify_conflicts(extracted_claims)
                ]
                conflicts_artifact = QueryConflictsArtifact(
                    query=query,
                    classification_model=conflict_classifier.model,
                    conflicts=conflicts,
                    conflict_count=len(conflicts),
                )
                (output_path / "query_conflicts.json").write_text(
                    json.dumps(conflicts_artifact.model_dump(mode="json"), indent=2),
                    encoding="utf-8",
                )
                singleton_observations = build_singleton_observations(extracted_claims)
                singletons_artifact = QuerySingletonsArtifact(
                    query=query,
                    singletons=singleton_observations,
                    singleton_count=len(singleton_observations),
                )
                (output_path / "query_singletons.json").write_text(
                    json.dumps(singletons_artifact.model_dump(mode="json"), indent=2),
                    encoding="utf-8",
                )
                needs_more_retrieval_conflict_count = sum(
                    1 for conflict in conflicts if conflict.needs_more_retrieval
                )
                follow_up_query_count = sum(
                    len(conflict.recommended_followup_queries) for conflict in conflicts
                )

            trace_writer.record(
                "chunks_selected_followup",
                inputs={"follow_up_query_count": len(followup_queries)},
                outputs={
                    "status": "completed" if followup_chunks else "skipped",
                    "selected_chunk_count": len(followup_chunks),
                    "selected_chunk_ids": followup_chunk_ids,
                    "added_claim_count": (
                        len(extracted_claims) - claim_count_before_followup if followup_chunks else 0
                    ),
                    "updated_conflict_count": len(conflicts),
                    "reason": None if followup_chunks else "no new follow-up chunks found",
                },
            )
        else:
            trace_writer.start("adaptive_retrieval_skipped")
            trace_writer.record(
                "adaptive_retrieval_skipped",
                inputs={
                    "needs_more_retrieval_conflict_count": needs_more_retrieval_conflict_count,
                    "follow_up_query_count": follow_up_query_count,
                },
                outputs={"status": "skipped", "reason": "adaptive retrieval not triggered"},
            )

            trace_writer.start("chunks_selected_followup")
            trace_writer.record(
                "chunks_selected_followup",
                inputs={"follow_up_query_count": follow_up_query_count},
                outputs={
                    "status": "skipped",
                    "selected_chunk_count": 0,
                    "selected_chunk_ids": [],
                    "reason": "adaptive retrieval not triggered",
                },
            )

        retrieved_evidence = _build_retrieved_evidence(top_chunk_results)
        answer_artifact: QuerySynthesisArtifact | None = None
        trace_writer.start("final_synthesis_generated")
        final_synthesis_event: TraceEvent
        if synthesizer is not None:
            answer_artifact = _coerce_synthesis_artifact(
                synthesizer.synthesize(
                    query=query,
                    query_plan=query_plan,
                    claims=extracted_claims,
                    conflict_groups=conflicts,
                    selected_chunks=selected_chunks,
                    retrieved_evidence=retrieved_evidence,
                    trace=trace_writer.events,
                    output_dir=output_path,
                )
            )
            final_synthesis_event = trace_writer.build_event(
                "final_synthesis_generated",
                inputs={
                    "claim_count": len(extracted_claims),
                    "conflict_count": len(conflicts),
                    "singleton_count": len(singleton_observations),
                },
                outputs={
                    "status": "completed",
                    "result_artifact": "query_results.json",
                    "answer_artifact": "query_answer.json",
                    "markdown_artifact": "query_answer.md",
                    "citation_count": answer_artifact.citation_count,
                },
                model=answer_artifact.synthesis_model,
            )
            final_trace = [*trace_writer.events, final_synthesis_event]
            answer_package = _coerce_answer_package(answer_artifact.answer_package)
            answer_package = answer_package.model_copy(
                update={
                    "trace": final_trace,
                    "trace_summary": _build_answer_trace_summary(
                        trace=final_trace,
                        claims=extracted_claims,
                        conflicts=conflicts,
                        citations=answer_package.citations,
                        retrieved_evidence=retrieved_evidence,
                    ),
                }
            )
            answer_artifact = _persist_answer_artifact(
                output_dir=output_path,
                artifact=answer_artifact,
                answer_package=answer_package,
            )
        else:
            final_synthesis_event = trace_writer.build_event(
                "final_synthesis_generated",
                inputs={
                    "claim_count": len(extracted_claims),
                    "conflict_count": len(conflicts),
                    "singleton_count": len(singleton_observations),
                },
                outputs={
                    "status": "skipped",
                    "reason": "final synthesis stage not implemented; returning structured query results only",
                    "result_artifact": "query_results.json",
                },
            )
            final_trace = list(trace_writer.events)

        result = {
            "query": query,
            "query_plan": query_plan.model_dump(mode="json"),
            "retrieval_queries": retrieval_queries,
            "scoring_weights": {
                "dense": DENSE_WEIGHT,
                "lexical": LEXICAL_WEIGHT,
                "section_prior": SECTION_WEIGHT,
            },
            "selection_policy": {
                "top_papers": top_papers,
                "max_chunks_per_paper": 2,
                "min_distinct_papers": 3,
                "followup_chunks": followup_chunk_ids,
            },
            "claim_summary": _build_claim_summary(
                claims_artifact,
                raw_claim_count=raw_claim_count,
                dropped_claim_count=len(dropped_claims),
            ),
            "conflict_summary": _build_conflict_summary(
                conflicts_artifact,
                followup_triggered=followup_triggered,
                followup_added_chunk_count=len(followup_chunk_ids),
            ),
            "singleton_summary": _build_singleton_summary(singletons_artifact),
            "conflicts": [conflict.model_dump(mode="json") for conflict in conflicts],
            "top_papers": top_paper_results,
            "top_chunks": top_chunk_results,
            "trace_artifact": "trace.json",
            "trace_summary": trace_writer.summary_for(final_trace),
        }
        if answer_artifact is not None:
            result["answer_summary"] = {
                "short_answer": answer_artifact.answer_package.short_answer,
                "answer_artifact": "query_answer.json",
                "markdown_artifact": "query_answer.md",
                "citation_count": answer_artifact.citation_count,
                "synthesis_model": answer_artifact.synthesis_model,
            }
        (output_path / "query_results.json").write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )
        if synthesizer is not None:
            trace_writer.events.append(final_synthesis_event)
        return result
    finally:
        trace_writer.flush()


def _write_jsonl(path: Path, records: Sequence[object]) -> None:
    lines = [
        json.dumps(record.model_dump(mode="json"), ensure_ascii=True)
        for record in records
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _pipeline_artifacts_exist(output_path: Path) -> bool:
    required = (
        output_path / "normalized_chunks.jsonl",
        output_path / "paper_summaries.jsonl",
        output_path / "embeddings.npz",
    )
    return all(path.exists() for path in required)


def _load_cached_manifest(
    output_path: Path,
    *,
    data_path: Path,
    embedding_model: str | None,
) -> dict[str, object]:
    manifest_path = output_path / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    embedded = _load_embedded_corpus_from_artifacts(output_path)
    model_name = embedding_model or "unknown"
    return _build_manifest(
        data_path=data_path,
        output_path=output_path,
        embedding_model=model_name,
        embedded=embedded,
    )


def _load_embedded_corpus_from_artifacts(output_path: Path) -> EmbeddedCorpus:
    chunks = _read_jsonl_models(output_path / "normalized_chunks.jsonl", NormalizedChunk)
    paper_summaries = _read_jsonl_models(output_path / "paper_summaries.jsonl", PaperSummary)
    matrices = np.load(output_path / "embeddings.npz")
    chunk_matrix = np.asarray(matrices["chunk_matrix"], dtype=np.float32)
    paper_summary_matrix = np.asarray(matrices["paper_summary_matrix"], dtype=np.float32)
    return EmbeddedCorpus(
        chunks=chunks,
        paper_summaries=paper_summaries,
        chunk_ids=[str(item) for item in matrices["chunk_ids"].tolist()],
        paper_summary_ids=[str(item) for item in matrices["paper_summary_ids"].tolist()],
        chunk_matrix=chunk_matrix,
        paper_summary_matrix=paper_summary_matrix,
        chunk_index=build_faiss_index(chunk_matrix),
        paper_summary_index=build_faiss_index(paper_summary_matrix),
    )


def _read_jsonl_models(path: Path, model_cls):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model_cls.model_validate_json(line) for line in lines if line.strip()]


def _write_embeddings(path: Path, embedded_corpus) -> None:
    np.savez_compressed(
        path,
        chunk_matrix=embedded_corpus.chunk_matrix,
        paper_summary_matrix=embedded_corpus.paper_summary_matrix,
        chunk_ids=np.asarray(embedded_corpus.chunk_ids),
        paper_summary_ids=np.asarray(embedded_corpus.paper_summary_ids),
    )


def _build_manifest(
    *,
    data_path: Path,
    output_path: Path,
    embedding_model: str,
    embedded,
) -> dict[str, object]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_path),
        "output_dir": str(output_path),
        "embedding_model": embedding_model,
        "chunk_count": len(embedded.chunks),
        "paper_summary_count": len(embedded.paper_summaries),
        "chunk_matrix_shape": list(embedded.chunk_matrix.shape),
        "paper_summary_matrix_shape": list(embedded.paper_summary_matrix.shape),
        "artifacts": {
            "normalized_chunks": "normalized_chunks.jsonl",
            "paper_summaries": "paper_summaries.jsonl",
            "embeddings": "embeddings.npz",
        },
    }


def _selected_chunks_from_results(*, embedded, top_chunk_results: Sequence[dict[str, object]]):
    by_id = {chunk.chunk_id: chunk for chunk in embedded.chunks}
    return [by_id[item["chunk_id"]] for item in top_chunk_results if item["chunk_id"] in by_id]


def _coerce_claim_extraction_batch(batch: object) -> ClaimExtractionBatch:
    if isinstance(batch, ClaimExtractionBatch):
        return batch.model_copy(update={"claims": canonicalize_claims(list(batch.claims))})
    if hasattr(batch, "model_dump"):
        coerced = ClaimExtractionBatch.model_validate(batch.model_dump(mode="json"))
    else:
        coerced = ClaimExtractionBatch.model_validate(batch)
    return coerced.model_copy(update={"claims": canonicalize_claims(list(coerced.claims))})


def _build_claim_summary(
    artifact: QueryClaimsArtifact,
    *,
    raw_claim_count: int | None = None,
    dropped_claim_count: int = 0,
) -> dict[str, object]:
    claims_by_type: dict[str, int] = {}
    claims_by_paper: dict[str, int] = {}
    for batch in artifact.batches:
        claims_by_paper[batch.paper_id] = claims_by_paper.get(batch.paper_id, 0) + len(batch.claims)
        for claim in batch.claims:
            claim_type = claim.claim_type.value
            claims_by_type[claim_type] = claims_by_type.get(claim_type, 0) + 1

    return {
        "claim_count": artifact.claim_count,
        "raw_claim_count": raw_claim_count if raw_claim_count is not None else artifact.claim_count,
        "dropped_claim_count": dropped_claim_count,
        "claims_by_type": claims_by_type,
        "claims_by_paper": claims_by_paper,
        "claims_artifact": "query_claims.json",
    }


def _coerce_conflict_group(conflict: object) -> ConflictGroup:
    if isinstance(conflict, ConflictGroup):
        return conflict
    if hasattr(conflict, "model_dump"):
        return ConflictGroup.model_validate(conflict.model_dump(mode="json"))
    return ConflictGroup.model_validate(conflict)


def _build_conflict_summary(
    artifact: QueryConflictsArtifact,
    *,
    followup_triggered: bool = False,
    followup_added_chunk_count: int = 0,
) -> dict[str, object]:
    statuses: dict[str, int] = {}
    for conflict in artifact.conflicts:
        status = conflict.status.value
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "conflict_count": artifact.conflict_count,
        "statuses": statuses,
        "followup_triggered": followup_triggered,
        "followup_added_chunk_count": followup_added_chunk_count,
        "conflicts_artifact": "query_conflicts.json",
    }


def _build_singleton_summary(artifact: QuerySingletonsArtifact) -> dict[str, object]:
    return {
        "singleton_count": artifact.singleton_count,
        "singletons_artifact": "query_singletons.json",
    }


def _build_retrieved_evidence(top_chunk_results: Sequence[dict[str, object]]) -> list[RetrievedEvidence]:
    return [
        RetrievedEvidence(
            chunk_id=item["chunk_id"],
            paper_id=item["paper_id"],
            dense_score=item.get("dense_score"),
            lexical_score=item.get("lexical_score"),
            final_score=item["final_score"],
            selection_reason=(
                f"Selected from {item['section']} with dense={item.get('dense_score', 0):.3f}, "
                f"lexical={item.get('lexical_score', 0):.3f}, final={item['final_score']:.3f}."
            ),
        )
        for item in top_chunk_results
    ]


def _coerce_answer_package(answer_package: object) -> AnswerPackage:
    if isinstance(answer_package, AnswerPackage):
        return answer_package
    if hasattr(answer_package, "model_dump"):
        return AnswerPackage.model_validate(answer_package.model_dump(mode="json"))
    return AnswerPackage.model_validate(answer_package)


def _persist_answer_artifact(
    *,
    output_dir: Path,
    artifact: QuerySynthesisArtifact,
    answer_package: AnswerPackage,
) -> QuerySynthesisArtifact:
    updated = artifact.model_copy(update={"answer_package": answer_package})
    (output_dir / "query_answer.md").write_text(updated.answer_markdown, encoding="utf-8")
    (output_dir / "query_answer.json").write_text(
        json.dumps(updated.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return updated


def _coerce_synthesis_artifact(artifact: object) -> QuerySynthesisArtifact:
    if isinstance(artifact, QuerySynthesisArtifact):
        return artifact
    if hasattr(artifact, "model_dump"):
        return QuerySynthesisArtifact.model_validate(artifact.model_dump(mode="json"))
    return QuerySynthesisArtifact.model_validate(artifact)


def _should_trigger_adaptive_retrieval(conflicts: Sequence[ConflictGroup]) -> bool:
    return any(
        conflict.status is ConflictStatus.DIRECT_CONFLICT
        or (
            conflict.status
            in {
                ConflictStatus.METHODOLOGICAL_VARIATION,
                ConflictStatus.INSUFFICIENT_EVIDENCE,
            }
            and (
                conflict.resolution_confidence is None
                or conflict.resolution_confidence < 0.95
            )
        )
        for conflict in conflicts
    )


def _build_followup_queries(
    *,
    conflicts: Sequence[ConflictGroup],
    query_plan,
) -> list[str]:
    seen: set[str] = set()
    queries: list[str] = []
    for query in [*query_plan.adaptive_query_templates, *[
        follow_up
        for conflict in conflicts
        for follow_up in conflict.recommended_followup_queries
    ]]:
        normalized = query.strip()
        if not normalized:
            continue
        lowered = normalized.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        queries.append(normalized)
    return queries


def _filter_claim_batches(
    *,
    batches: Sequence[ClaimExtractionBatch],
    query_plan,
) -> tuple[list[ClaimExtractionBatch], list[object]]:
    filtered_batches: list[ClaimExtractionBatch] = []
    dropped_claims: list[object] = []

    for batch in batches:
        filtered_claims, dropped = filter_claims_for_query(batch.claims, query_plan=query_plan)
        filtered_batches.append(batch.model_copy(update={"claims": filtered_claims}))
        dropped_claims.extend(dropped)

    return filtered_batches, dropped_claims


def _build_answer_trace_summary(
    *,
    trace: Sequence[TraceEvent],
    claims,
    conflicts,
    citations,
    retrieved_evidence,
) -> dict[str, int]:
    return {
        "step_count": len(trace),
        "retrieved_chunk_count": len(retrieved_evidence),
        "claim_count": len(claims),
        "conflict_count": len(conflicts),
        "cited_paper_count": len({citation.paper_id for citation in citations}),
    }


if __name__ == "__main__":
    raise SystemExit(main())
