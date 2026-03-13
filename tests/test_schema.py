from datetime import date, datetime, timezone
from enum import Enum

import pytest
from pydantic import ValidationError

from schema import (
    AnswerPackage,
    AtomicClaim,
    Citation,
    ClaimExtractionBatch,
    ClaimType,
    ConflictGroup,
    ConflictStatus,
    GroundingBox,
    NormalizedChunk,
    NormalizedValue,
    QueryClaimsArtifact,
    QuerySynthesisArtifact,
    RetrievedEvidence,
    TraceEvent,
)


def build_chunk() -> NormalizedChunk:
    return NormalizedChunk(
        paper_id="paper-1",
        paper_title="NVX-0228 Paper",
        publication_date=date(2023, 6, 15),
        journal="Journal of Medicinal Chemistry",
        sample_size=48,
        chunk_id="chunk-1",
        chunk_type="text",
        section="Results",
        page=3,
        content="NVX-0228 demonstrated an IC50 of 12 nM.",
        grounding_box=GroundingBox(left=0.1, top=0.2, right=0.8, bottom=0.6),
        paper_chunk_index=2,
    )


def test_atomic_claim_keeps_structured_context_fields():
    claim = AtomicClaim(
        claim_id="claim-1",
        paper_id="paper-1",
        source_chunk_id="chunk-1",
        claim_type=ClaimType.IC50,
        property_name="IC50 (BRD4-BD1)",
        value_text="12 nM",
        value_numeric=12.0,
        comparator="=",
        units="nM",
        assay_type="TR-FRET",
        measurement_method="full-length BRD4 protein",
        species="human",
        trial_id="NCT05123456",
        trial_phase="Phase I",
        cohort="dose-escalation",
        timepoint="initial readout",
        dose="200 mg BID",
        sample_size=48,
        confidence=0.91,
        normalized_value=NormalizedValue(raw_text="12 nM", value=12.0, unit="nM", comparator="="),
        nct_ids=["NCT05123456"],
    )

    assert claim.claim_id == "claim-1"
    assert claim.claim_type is ClaimType.IC50
    assert claim.assay_type == "TR-FRET"
    assert claim.trial_id == "NCT05123456"
    assert claim.value_numeric == 12.0
    assert claim.units == "nM"
    assert claim.normalized_value.unit == "nM"
    assert claim.nct_ids == ["NCT05123456"]
    assert claim.target_name is None
    assert claim.target_domain is None


def test_normalized_value_supports_ranges():
    normalized = NormalizedValue(
        raw_text="8.5-10.2 nM",
        comparator="range",
        value_min=8.5,
        value_max=10.2,
        unit="nM",
    )

    assert normalized.comparator == "range"
    assert normalized.value_min == 8.5
    assert normalized.value_max == 10.2
    assert normalized.unit == "nM"


def test_conflict_group_supports_follow_up_decision_fields():
    conflict = ConflictGroup(
        conflict_id="conflict-1",
        property_name="Mechanism of action",
        status=ConflictStatus.DIRECT_CONFLICT,
        participating_papers=["paper-1", "paper-4"],
        claim_ids=["claim-1", "claim-2"],
        reasoning="Competitive and allosteric mechanism claims cannot both hold in the same binding context.",
        resolution_confidence=0.82,
        needs_more_retrieval=True,
        recommended_followup_queries=[
            "Find structural evidence for NVX-0228 binding mode",
        ],
    )

    assert conflict.status is ConflictStatus.DIRECT_CONFLICT
    assert conflict.needs_more_retrieval is True
    assert conflict.recommended_followup_queries == [
        "Find structural evidence for NVX-0228 binding mode"
    ]


def test_answer_package_uses_structured_citations_and_trace_events():
    chunk = build_chunk()
    evidence = RetrievedEvidence(
        chunk_id=chunk.chunk_id,
        paper_id=chunk.paper_id,
        dense_score=0.84,
        lexical_score=0.65,
        final_score=0.79,
        selection_reason="Top semantic hit and high keyword overlap for IC50.",
    )
    citation = Citation(
        paper_id=chunk.paper_id,
        chunk_id=chunk.chunk_id,
        page=chunk.page,
    )
    trace = TraceEvent(
        event_type="retrieve",
        step="retrieve_top_k",
        timestamp=datetime(2026, 3, 12, 19, 0, tzinfo=timezone.utc),
        inputs={"query": "What is the IC50 of NVX-0228?"},
        outputs={"selected_chunks": ["chunk-1"]},
        latency_ms=118,
    )

    answer = AnswerPackage(
        query="What is the IC50 of NVX-0228?",
        short_answer="Reported BRD4-BD1 IC50 values range from 8.5 to 15.3 nM across papers.",
        evidence=[evidence],
        conflicts=[],
        synthesis="The papers agree that NVX-0228 is low-nanomolar potent, but assay methodology changes the reported value.",
        citations=[citation],
        trace_summary={"steps": 1},
        trace=[trace],
    )

    assert answer.citations[0].chunk_id == "chunk-1"
    assert answer.trace[0].event_type == "retrieve"
    assert answer.evidence[0].final_score == pytest.approx(0.79)


def test_claim_type_must_be_known_enum_value():
    with pytest.raises(ValidationError):
        AtomicClaim(
            claim_id="claim-1",
            paper_id="paper-1",
            source_chunk_id="chunk-1",
            claim_type="made_up_type",
            property_name="Unknown",
            value_text="mystery",
        )


def test_status_values_are_string_enums_for_serialization():
    assert issubclass(ClaimType, Enum)
    assert issubclass(ConflictStatus, Enum)
    assert ClaimType.IC50.value == "ic50"
    assert ConflictStatus.TEMPORAL_UPDATE.value == "temporal_update"


def test_query_claims_artifact_counts_batches():
    artifact = QueryClaimsArtifact(
        query="What is the IC50 of NVX-0228?",
        extraction_model="gpt-5-mini-2025-08-07",
        selected_chunk_ids=["chunk-1"],
        batches=[
            ClaimExtractionBatch(
                chunk_id="chunk-1",
                paper_id="paper-1",
                paper_title="Paper 1",
                section="Results",
                page=3,
                chunk_type="text",
                claims=[],
            )
        ],
        claim_count=0,
    )

    assert artifact.extraction_model == "gpt-5-mini-2025-08-07"
    assert artifact.selected_chunk_ids == ["chunk-1"]


def test_query_synthesis_artifact_wraps_answer_package_and_metadata():
    trace = TraceEvent(
        event_type="synthesize",
        step="synthesize_answer",
        timestamp=datetime(2026, 3, 12, 19, 5, tzinfo=timezone.utc),
        inputs={"query": "What is the IC50 of NVX-0228?"},
        outputs={"supporting_chunk_ids": ["chunk-1"]},
        latency_ms=142,
    )
    answer = AnswerPackage(
        query="What is the IC50 of NVX-0228?",
        short_answer="NVX-0228 is reported as low-nanomolar across papers.",
        evidence=[],
        conflicts=[],
        synthesis="## Question\nWhat is the IC50 of NVX-0228?",
        citations=[Citation(paper_id="paper-1", chunk_id="chunk-1", page=3)],
        trace_summary={"step_count": 1},
        trace=[trace],
    )

    artifact = QuerySynthesisArtifact(
        query="What is the IC50 of NVX-0228?",
        synthesis_model="gpt-5-mini-2025-08-07",
        answer_markdown="## Question\nWhat is the IC50 of NVX-0228?\n\n## Citations\npaper-1 | NVX-0228 Paper | p.3",
        selected_chunk_ids=["chunk-1"],
        supporting_chunk_ids=["chunk-1"],
        claim_count=2,
        conflict_count=1,
        citation_count=1,
        answer_package=answer,
    )

    assert artifact.synthesis_model == "gpt-5-mini-2025-08-07"
    assert artifact.supporting_chunk_ids == ["chunk-1"]
    assert artifact.answer_package.short_answer.startswith("NVX-0228")


def test_atomic_claim_supports_target_and_relevance_fields():
    claim = AtomicClaim(
        claim_id="claim-1",
        paper_id="paper-1",
        source_chunk_id="chunk-1",
        claim_type=ClaimType.IC50,
        property_name="IC50 (BRD4-BD1)",
        value_text="8.5 nM",
        target_name="BRD4",
        target_domain="BD1",
        relevance_rationale="Direct on-target potency measurement for the user query.",
    )

    assert claim.target_name == "BRD4"
    assert claim.target_domain == "BD1"
    assert "on-target potency" in claim.relevance_rationale
