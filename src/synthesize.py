from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from openai import OpenAI

from config import AppConfig
from router import QueryPlan
from schema import (
    AnswerPackage,
    AtomicClaim,
    Citation,
    ConflictGroup,
    ConflictStatus,
    NormalizedChunk,
    QuerySynthesisArtifact,
    RetrievedEvidence,
    SchemaModel,
    TraceEvent,
)


class ConflictInterpretationOutput(SchemaModel):
    conflict_id: str
    property_name: str
    status: ConflictStatus
    interpretation: str
    is_unresolved: bool = False


class SynthesisOutput(SchemaModel):
    short_answer: str
    narrative_markdown: str
    conflict_interpretations: list[ConflictInterpretationOutput]
    supporting_chunk_ids: list[str]


class Synthesizer:
    def __init__(self, *, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    @classmethod
    def from_config(cls, config: AppConfig) -> "Synthesizer":
        return cls(client=OpenAI(api_key=config.openai_api_key), model=config.models.generation)

    def synthesize(
        self,
        *,
        query: str,
        query_plan: QueryPlan,
        claims: Sequence[AtomicClaim],
        conflict_groups: Sequence[ConflictGroup],
        selected_chunks: Sequence[NormalizedChunk],
        retrieved_evidence: Sequence[RetrievedEvidence],
        trace: Sequence[TraceEvent],
        output_dir: Path,
    ) -> QuerySynthesisArtifact:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not claims:
            artifact = self._build_empty_artifact(
                query=query,
                selected_chunks=selected_chunks,
                conflict_groups=conflict_groups,
                retrieved_evidence=retrieved_evidence,
                trace=trace,
            )
            self._write_artifact(output_dir, artifact)
            return artifact

        selected_chunk_map = {chunk.chunk_id: chunk for chunk in selected_chunks}
        response = self.client.responses.parse(
            model=self.model,
            text_format=SynthesisOutput,
            input=self._build_synthesis_input(
                query=query,
                query_plan=query_plan,
                claims=claims,
                conflict_groups=conflict_groups,
                selected_chunks=selected_chunks,
            ),
            instructions=build_synthesis_instructions(),
            text={"verbosity": "low"},
        )
        parsed = SynthesisOutput.model_validate(response.output_parsed)
        supporting_chunk_ids = self._validate_supporting_chunk_ids(
            supporting_chunk_ids=parsed.supporting_chunk_ids,
            selected_chunk_map=selected_chunk_map,
            claim_count=len(claims),
        )
        self._validate_conflict_interpretations(
            conflict_groups=conflict_groups,
            conflict_interpretations=parsed.conflict_interpretations,
            narrative_markdown=parsed.narrative_markdown,
            query=query,
            query_plan=query_plan,
            short_answer=parsed.short_answer,
        )
        citations = self._build_citations(
            supporting_chunk_ids=supporting_chunk_ids,
            selected_chunk_map=selected_chunk_map,
        )
        answer_markdown = self._append_citations_section(parsed.narrative_markdown, citations, selected_chunk_map)
        answer_package = AnswerPackage(
            query=query,
            short_answer=parsed.short_answer,
            evidence=list(retrieved_evidence),
            conflicts=list(conflict_groups),
            synthesis=parsed.narrative_markdown,
            citations=citations,
            trace_summary=_build_trace_summary(
                trace=trace,
                claims=claims,
                conflict_groups=conflict_groups,
                citations=citations,
                retrieved_evidence=retrieved_evidence,
            ),
            trace=list(trace),
        )
        artifact = QuerySynthesisArtifact(
            query=query,
            synthesis_model=self.model,
            answer_markdown=answer_markdown,
            selected_chunk_ids=[chunk.chunk_id for chunk in selected_chunks],
            supporting_chunk_ids=supporting_chunk_ids,
            claim_count=len(claims),
            conflict_count=len(conflict_groups),
            citation_count=len(citations),
            answer_package=answer_package,
        )
        self._write_artifact(output_dir, artifact)
        return artifact

    def _build_empty_artifact(
        self,
        *,
        query: str,
        selected_chunks: Sequence[NormalizedChunk],
        conflict_groups: Sequence[ConflictGroup],
        retrieved_evidence: Sequence[RetrievedEvidence],
        trace: Sequence[TraceEvent],
    ) -> QuerySynthesisArtifact:
        narrative = (
            f"## Question\n{query}\n\n"
            "## Short Answer\n[INSUFFICIENT EVIDENCE] No extracted claims were available for synthesis.\n\n"
            "## Evidence From Multiple Papers\nNo answer-bearing claims were extracted from the selected chunks.\n\n"
            "## Conflicts and How to Interpret Them\nNo comparative conflicts were detected because there were no extracted claims to compare.\n\n"
            "## Bottom-Line Synthesis\nThe current retrieval set does not contain enough extracted evidence to answer the query confidently."
        )
        answer_markdown = f"{narrative}\n\n## Citations\nNo supporting citations were available."
        answer_package = AnswerPackage(
            query=query,
            short_answer="[INSUFFICIENT EVIDENCE] No extracted claims were available for synthesis.",
            evidence=list(retrieved_evidence),
            conflicts=list(conflict_groups),
            synthesis=narrative,
            citations=[],
            trace_summary=_build_trace_summary(
                trace=trace,
                claims=[],
                conflict_groups=conflict_groups,
                citations=[],
                retrieved_evidence=retrieved_evidence,
            ),
            trace=list(trace),
        )
        return QuerySynthesisArtifact(
            query=query,
            synthesis_model=self.model,
            answer_markdown=answer_markdown,
            selected_chunk_ids=[chunk.chunk_id for chunk in selected_chunks],
            supporting_chunk_ids=[],
            claim_count=0,
            conflict_count=len(conflict_groups),
            citation_count=0,
            answer_package=answer_package,
        )

    def _build_synthesis_input(
        self,
        *,
        query: str,
        query_plan: QueryPlan,
        claims: Sequence[AtomicClaim],
        conflict_groups: Sequence[ConflictGroup],
        selected_chunks: Sequence[NormalizedChunk],
    ) -> str:
        claim_lines = [
            "| claim_id | paper_id | paper_title | source_chunk_id | property_name | canonical_property | grouping_key | value_text | units | assay_type | measurement_method | species | trial_phase | cohort | dose | sample_size | page |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        chunk_by_id = {chunk.chunk_id: chunk for chunk in selected_chunks}
        for claim in claims:
            chunk = chunk_by_id.get(claim.source_chunk_id)
            page = chunk.page + 1 if chunk is not None else "?"
            paper_title = chunk.paper_title if chunk is not None else ""
            claim_lines.append(
                "| {claim_id} | {paper_id} | {paper_title} | {source_chunk_id} | {property_name} | {canonical_property} | {grouping_key} | {value_text} | {units} | {assay_type} | {measurement_method} | {species} | {trial_phase} | {cohort} | {dose} | {sample_size} | {page} |".format(
                    claim_id=claim.claim_id,
                    paper_id=claim.paper_id,
                    paper_title=paper_title,
                    source_chunk_id=claim.source_chunk_id,
                    property_name=claim.property_name,
                    canonical_property=claim.canonical_property,
                    grouping_key=claim.grouping_key,
                    value_text=claim.value_text,
                    units=claim.units or "",
                    assay_type=claim.assay_type or "",
                    measurement_method=claim.measurement_method or "",
                    species=claim.species or "",
                    trial_phase=claim.trial_phase or "",
                    cohort=claim.cohort or "",
                    dose=claim.dose or "",
                    sample_size=claim.sample_size or "",
                    page=page,
                )
            )

        conflict_lines = [
            "| conflict_id | property_name | grouping_key | status | reasoning | needs_more_retrieval | recommended_followup_queries |",
            "|---|---|---|---|---|---|---|",
        ]
        for conflict in conflict_groups:
            conflict_lines.append(
                "| {conflict_id} | {property_name} | {grouping_key} | {status} | {reasoning} | {needs_more_retrieval} | {recommended_followup_queries} |".format(
                    conflict_id=conflict.conflict_id,
                    property_name=conflict.property_name,
                    grouping_key=conflict.grouping_key or "",
                    status=conflict.status.value,
                    reasoning=conflict.reasoning,
                    needs_more_retrieval=str(conflict.needs_more_retrieval).lower(),
                    recommended_followup_queries=", ".join(conflict.recommended_followup_queries),
                )
            )

        chunk_lines: list[str] = []
        for chunk in selected_chunks:
            excerpt = chunk.retrieval_text if chunk.chunk_type == "table_row" else chunk.content
            chunk_lines.extend(
                [
                    f"chunk_id: {chunk.chunk_id}",
                    f"paper_id: {chunk.paper_id}",
                    f"paper_title: {chunk.paper_title}",
                    f"section: {chunk.section}",
                    f"page: {chunk.page + 1}",
                    f"excerpt: {excerpt.strip()}",
                    "",
                ]
            )

        return "\n".join(
            [
                f"query: {query}",
                f"query_category: {query_plan.category}",
                "query_must_have_properties: " + ", ".join(query_plan.must_have_properties),
                "query_comparison_rules: " + " | ".join(query_plan.comparison_rules),
                "",
                "CLAIMS:",
                *claim_lines,
                "",
                "CONFLICTS:",
                *conflict_lines,
                "",
                "CHUNK EVIDENCE:",
                *chunk_lines,
            ]
        )

    def _validate_supporting_chunk_ids(
        self,
        *,
        supporting_chunk_ids: Sequence[str],
        selected_chunk_map: dict[str, NormalizedChunk],
        claim_count: int,
    ) -> list[str]:
        unique_ids: list[str] = []
        seen: set[str] = set()
        for chunk_id in supporting_chunk_ids:
            if chunk_id not in selected_chunk_map:
                raise ValueError(f"Unknown supporting chunk_id: {chunk_id}")
            if chunk_id not in seen:
                seen.add(chunk_id)
                unique_ids.append(chunk_id)
        if claim_count > 0 and not unique_ids:
            raise ValueError("Supporting chunk ids are required when claims are present")
        return unique_ids

    def _validate_conflict_interpretations(
        self,
        *,
        conflict_groups: Sequence[ConflictGroup],
        conflict_interpretations: Sequence[ConflictInterpretationOutput],
        narrative_markdown: str,
        query: str,
        query_plan: QueryPlan,
        short_answer: str,
    ) -> None:
        by_id = {item.conflict_id: item for item in conflict_interpretations}
        narrative_lower = narrative_markdown.lower()
        if "## Citations" in narrative_markdown:
            raise ValueError("narrative_markdown must not include the citations section")
        required_headings = (
            "## Question",
            "## Short Answer",
            "## Evidence From Multiple Papers",
            "## Conflicts and How to Interpret Them",
            "## Bottom-Line Synthesis",
        )
        for heading in required_headings:
            occurrences = narrative_markdown.count(heading)
            if occurrences == 0:
                raise ValueError(f"narrative_markdown is missing required heading: {heading}")
            if occurrences > 1:
                raise ValueError(f"narrative_markdown contains duplicate heading: {heading}")
        self._validate_query_specific_narrative(
            query=query,
            query_plan=query_plan,
            short_answer=short_answer,
        )
        for conflict in conflict_groups:
            parsed = by_id.get(conflict.conflict_id)
            if parsed is None:
                continue
            if conflict.status is ConflictStatus.DIRECT_CONFLICT and not parsed.is_unresolved:
                raise ValueError(f"Direct conflict {conflict.conflict_id} must be marked unresolved")
        if any(conflict.status is ConflictStatus.DIRECT_CONFLICT for conflict in conflict_groups):
            if "unresolved" not in narrative_lower:
                raise ValueError("Narrative markdown must label direct conflicts as unresolved")

    def _validate_query_specific_narrative(
        self,
        *,
        query: str,
        query_plan: QueryPlan,
        short_answer: str,
    ) -> None:
        short_answer_lower = short_answer.lower()
        query_lower = query.lower()
        if (
            query_plan.category == "potency"
            and "ic50" in query_lower
            and "ic50" not in short_answer_lower
        ):
            raise ValueError("Potency short_answer must foreground IC50")

    def _build_citations(
        self,
        *,
        supporting_chunk_ids: Sequence[str],
        selected_chunk_map: dict[str, NormalizedChunk],
    ) -> list[Citation]:
        citations: list[Citation] = []
        seen: set[tuple[str, str, int]] = set()
        for chunk_id in supporting_chunk_ids:
            chunk = selected_chunk_map[chunk_id]
            key = (chunk.paper_id, chunk.chunk_id, chunk.page)
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                Citation(
                    paper_id=chunk.paper_id,
                    chunk_id=chunk.chunk_id,
                    page=chunk.page,
                )
            )
        return citations

    def _append_citations_section(
        self,
        narrative_markdown: str,
        citations: Sequence[Citation],
        selected_chunk_map: dict[str, NormalizedChunk],
    ) -> str:
        citation_lines = ["## Citations"]
        if not citations:
            citation_lines.append("No supporting citations were available.")
        else:
            for citation in citations:
                chunk = selected_chunk_map[citation.chunk_id]
                citation_lines.append(
                    f"{citation.paper_id} | {chunk.paper_title} | p.{citation.page + 1}"
                )
        return narrative_markdown.rstrip() + "\n\n" + "\n".join(citation_lines)

    def _write_artifact(self, output_dir: Path, artifact: QuerySynthesisArtifact) -> None:
        (output_dir / "query_answer.md").write_text(artifact.answer_markdown, encoding="utf-8")
        (output_dir / "query_answer.json").write_text(
            json.dumps(artifact.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )


def _build_trace_summary(
    *,
    trace: Sequence[TraceEvent],
    claims: Sequence[AtomicClaim],
    conflict_groups: Sequence[ConflictGroup],
    citations: Sequence[Citation],
    retrieved_evidence: Sequence[RetrievedEvidence],
) -> dict[str, int]:
    return {
        "step_count": len(trace),
        "retrieved_chunk_count": len(retrieved_evidence),
        "claim_count": len(claims),
        "conflict_count": len(conflict_groups),
        "cited_paper_count": len({citation.paper_id for citation in citations}),
    }


def build_synthesis_instructions() -> str:
    return """
Synthesize a conflict-aware answer from the provided claims, conflict analysis, and chunk evidence.

Return:
- short_answer: a concise direct answer grounded in the evidence
- narrative_markdown: markdown prose with exactly these headings:
  ## Question
  ## Short Answer
  ## Evidence From Multiple Papers
  ## Conflicts and How to Interpret Them
  ## Bottom-Line Synthesis
- conflict_interpretations: one item per relevant conflict that explains what the disagreement means
- supporting_chunk_ids: the chunk_ids that directly support the answer

Rules:
- Use only the supplied evidence.
- Do not include a citations section in narrative_markdown.
- You may use inline citations like (paper_id, p.N) inside the prose.
- If a conflict has status direct_conflict, mark it unresolved in conflict_interpretations and in the prose.
- If no comparative conflicts are present, explicitly say so in the conflicts section.
- Every supporting_chunk_id must come from the provided chunk evidence.
- For potency queries, lead with IC50 in the short answer when IC50 is the asked-for endpoint; keep Kd and selectivity as supporting context unless the query asks for them directly.
- For toxicity queries, lead with observed adverse events, grade, frequency, and dose context.
- For mechanism queries, explicitly compare competing mechanisms rather than collapsing them into a single claim.
""".strip()
