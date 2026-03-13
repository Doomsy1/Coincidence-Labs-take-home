from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from router import QueryPlan
from schema import (
    AtomicClaim,
    ClaimType,
    ConflictGroup,
    ConflictStatus,
    NormalizedChunk,
    NormalizedValue,
    RetrievedEvidence,
    TraceEvent,
)
from synthesize import Synthesizer, build_synthesis_instructions


class FakeResponsesClient:
    def __init__(self, parsed_output):
        self.parsed_output = parsed_output
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_parsed=self.parsed_output)


class FakeOpenAIClient:
    def __init__(self, parsed_output):
        self.responses = FakeResponsesClient(parsed_output)


def build_chunk(*, chunk_id: str = "paper-1::chunk-1", page: int = 3, content: str) -> NormalizedChunk:
    return NormalizedChunk(
        paper_id="paper-1",
        paper_title="Paper 1",
        publication_date=date(2024, 1, 15),
        journal="Journal A",
        sample_size=48,
        chunk_id=chunk_id,
        chunk_type="text",
        section="Results",
        page=page,
        content=content,
        retrieval_text=content,
        paper_chunk_index=0,
    )


def build_claim(*, chunk_id: str = "paper-1::chunk-1") -> AtomicClaim:
    return AtomicClaim(
        claim_id=f"{chunk_id}::claim-1",
        paper_id="paper-1",
        source_chunk_id=chunk_id,
        claim_type=ClaimType.IC50,
        property_name="IC50",
        canonical_property="ic50",
        grouping_key="ic50::brd4-bd1",
        grouping_label="IC50 (BRD4-BD1)",
        value_text="12 nM",
        normalized_value=NormalizedValue(raw_text="12 nM", value=12.0, unit="nM", comparator="="),
        assay_type="TR-FRET",
        species="human",
        sample_size=48,
    )


def build_query_plan() -> QueryPlan:
    return QueryPlan(
        category="potency",
        must_have_properties=["IC50", "Kd", "selectivity"],
        expected_units=["nM", "uM"],
        preferred_sections=["Results", "Discussion"],
        follow_up_terms=["binding affinity"],
        comparison_rules=["IC50 values from different assay types are methodological_variation"],
    )


def build_trace() -> list[TraceEvent]:
    return [
        TraceEvent(
            event_type="retrieve",
            step="retrieve_chunks",
            timestamp=datetime(2026, 3, 13, 9, 0, tzinfo=timezone.utc),
            inputs={"query": "What is the IC50 of NVX-0228?"},
            outputs={"selected_chunks": ["paper-1::chunk-1"]},
            latency_ms=110,
        )
    ]


def test_synthesizer_writes_artifacts_and_appends_deterministic_citations(tmp_path: Path):
    parsed_output = {
        "short_answer": "NVX-0228 has an IC50 in the low-nanomolar range in the retrieved evidence.",
        "narrative_markdown": (
            "## Question\nWhat is the IC50 of NVX-0228?\n\n"
            "## Short Answer\nNVX-0228 shows low-nanomolar potency (paper-1, p.3).\n\n"
            "## Evidence From Multiple Papers\nPaper 1 reports 12 nM (paper-1, p.3).\n\n"
            "## Conflicts and How to Interpret Them\nNo comparative conflicts were detected from the extracted claims.\n\n"
            "## Bottom-Line Synthesis\nThe retrieved evidence supports low-nanomolar potency (paper-1, p.3)."
        ),
        "conflict_interpretations": [],
        "supporting_chunk_ids": ["paper-1::chunk-1"],
    }
    synthesizer = Synthesizer(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")
    chunk = build_chunk(content="NVX-0228 demonstrated an IC50 of 12 nM.")
    artifact = synthesizer.synthesize(
        query="What is the IC50 of NVX-0228?",
        query_plan=build_query_plan(),
        claims=[build_claim()],
        conflict_groups=[],
        selected_chunks=[chunk],
        retrieved_evidence=[
            RetrievedEvidence(
                chunk_id=chunk.chunk_id,
                paper_id=chunk.paper_id,
                dense_score=0.85,
                lexical_score=0.7,
                final_score=0.8,
                selection_reason="Top chunk",
            )
        ],
        trace=build_trace(),
        output_dir=tmp_path,
    )

    assert artifact.supporting_chunk_ids == ["paper-1::chunk-1"]
    assert artifact.answer_package.citations[0].chunk_id == "paper-1::chunk-1"
    assert "## Citations" in artifact.answer_markdown
    assert "paper-1 | Paper 1 | p.4" in artifact.answer_markdown
    assert (tmp_path / "query_answer.md").exists()
    payload = json.loads((tmp_path / "query_answer.json").read_text(encoding="utf-8"))
    assert payload["answer_package"]["short_answer"].startswith("NVX-0228 has an IC50")


def test_synthesizer_rejects_unknown_supporting_chunk_ids(tmp_path: Path):
    parsed_output = {
        "short_answer": "answer",
        "narrative_markdown": (
            "## Question\nQ\n\n## Short Answer\nA\n\n## Evidence From Multiple Papers\nB\n\n"
            "## Conflicts and How to Interpret Them\nC\n\n## Bottom-Line Synthesis\nD"
        ),
        "conflict_interpretations": [],
        "supporting_chunk_ids": ["missing::chunk-9"],
    }
    synthesizer = Synthesizer(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")

    with pytest.raises(ValueError, match="Unknown supporting chunk_id"):
        synthesizer.synthesize(
            query="What is the IC50 of NVX-0228?",
            query_plan=build_query_plan(),
            claims=[build_claim()],
            conflict_groups=[],
            selected_chunks=[build_chunk(content="NVX-0228 demonstrated an IC50 of 12 nM.")],
            retrieved_evidence=[],
            trace=build_trace(),
            output_dir=tmp_path,
        )


def test_synthesizer_skips_llm_when_no_claims(tmp_path: Path):
    client = FakeOpenAIClient(
        {
            "short_answer": "should not be used",
            "narrative_markdown": "should not be used",
            "conflict_interpretations": [],
            "supporting_chunk_ids": [],
        }
    )
    synthesizer = Synthesizer(client=client, model="gpt-5-mini-2025-08-07")

    artifact = synthesizer.synthesize(
        query="What is the IC50 of NVX-0228?",
        query_plan=build_query_plan(),
        claims=[],
        conflict_groups=[],
        selected_chunks=[build_chunk(content="Background only.")],
        retrieved_evidence=[],
        trace=build_trace(),
        output_dir=tmp_path,
    )

    assert client.responses.calls == []
    assert artifact.answer_package.citations == []
    assert "INSUFFICIENT EVIDENCE" in artifact.answer_package.short_answer
    assert "## Citations" in artifact.answer_markdown


def test_synthesizer_requires_direct_conflicts_to_be_marked_unresolved(tmp_path: Path):
    parsed_output = {
        "short_answer": "The evidence conflicts.",
        "narrative_markdown": (
            "## Question\nQ\n\n## Short Answer\nA\n\n## Evidence From Multiple Papers\nB\n\n"
            "## Conflicts and How to Interpret Them\nConflict exists.\n\n## Bottom-Line Synthesis\nD"
        ),
        "conflict_interpretations": [
            {
                "conflict_id": "conflict::mechanism::direct_conflict",
                "property_name": "mechanism",
                "status": "direct_conflict",
                "interpretation": "These claims disagree.",
                "is_unresolved": False,
            }
        ],
        "supporting_chunk_ids": ["paper-1::chunk-1"],
    }
    synthesizer = Synthesizer(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")
    conflict = ConflictGroup(
        conflict_id="conflict::mechanism::direct_conflict",
        property_name="mechanism",
        status=ConflictStatus.DIRECT_CONFLICT,
        participating_papers=["paper-1", "paper-2"],
        claim_ids=["claim-1", "claim-2"],
        reasoning="The papers disagree on the mechanism.",
    )

    with pytest.raises(ValueError, match="must be marked unresolved"):
        synthesizer.synthesize(
            query="What is the mechanism of action of NVX-0228?",
            query_plan=build_query_plan(),
            claims=[build_claim()],
            conflict_groups=[conflict],
            selected_chunks=[build_chunk(content="Mechanism evidence")],
            retrieved_evidence=[],
            trace=build_trace(),
            output_dir=tmp_path,
        )


def test_synthesizer_rejects_potency_short_answer_that_leads_with_kd(tmp_path: Path):
    parsed_output = {
        "short_answer": "Kd values are low-nanomolar across studies.",
        "narrative_markdown": (
            "## Question\nWhat is the IC50 of NVX-0228?\n\n"
            "## Short Answer\nKd values are low-nanomolar across studies.\n\n"
            "## Evidence From Multiple Papers\nPaper 1 reports IC50 of 12 nM (paper-1, p.3).\n\n"
            "## Conflicts and How to Interpret Them\nNo comparative conflicts were detected from the extracted claims.\n\n"
            "## Bottom-Line Synthesis\nThe evidence supports low-nanomolar potency (paper-1, p.3)."
        ),
        "conflict_interpretations": [],
        "supporting_chunk_ids": ["paper-1::chunk-1"],
    }
    synthesizer = Synthesizer(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")

    with pytest.raises(ValueError, match="Potency short_answer must foreground IC50"):
        synthesizer.synthesize(
            query="What is the IC50 of NVX-0228?",
            query_plan=build_query_plan(),
            claims=[build_claim()],
            conflict_groups=[],
            selected_chunks=[build_chunk(content="NVX-0228 demonstrated an IC50 of 12 nM.")],
            retrieved_evidence=[],
            trace=build_trace(),
            output_dir=tmp_path,
        )


def test_synthesizer_uses_one_based_pages_in_prompt_context(tmp_path: Path):
    parsed_output = {
        "short_answer": "NVX-0228 shows low-nanomolar IC50 potency in the retrieved evidence.",
        "narrative_markdown": (
            "## Question\nWhat is the IC50 of NVX-0228?\n\n"
            "## Short Answer\nNVX-0228 shows low-nanomolar potency (paper-1, p.4).\n\n"
            "## Evidence From Multiple Papers\nPaper 1 reports 12 nM (paper-1, p.4).\n\n"
            "## Conflicts and How to Interpret Them\nNo comparative conflicts were detected from the extracted claims.\n\n"
            "## Bottom-Line Synthesis\nThe retrieved evidence supports low-nanomolar potency (paper-1, p.4)."
        ),
        "conflict_interpretations": [],
        "supporting_chunk_ids": ["paper-1::chunk-1"],
    }
    client = FakeOpenAIClient(parsed_output)
    synthesizer = Synthesizer(client=client, model="gpt-5-mini-2025-08-07")

    synthesizer.synthesize(
        query="What is the IC50 of NVX-0228?",
        query_plan=build_query_plan(),
        claims=[build_claim()],
        conflict_groups=[],
        selected_chunks=[build_chunk(content="NVX-0228 demonstrated an IC50 of 12 nM.")],
        retrieved_evidence=[],
        trace=build_trace(),
        output_dir=tmp_path,
    )

    prompt = client.responses.calls[0]["input"]
    assert "| paper-1::chunk-1::claim-1 | paper-1 | Paper 1 | paper-1::chunk-1 | IC50 | ic50 | ic50::brd4-bd1 | 12 nM" in prompt
    assert "| 4 |" in prompt
    assert "page: 4" in prompt


def test_synthesizer_prompt_includes_canonical_property_and_grouping_key_columns(tmp_path: Path):
    parsed_output = {
        "short_answer": "NVX-0228 shows low-nanomolar IC50 potency in the retrieved evidence.",
        "narrative_markdown": (
            "## Question\nWhat is the IC50 of NVX-0228?\n\n"
            "## Short Answer\nNVX-0228 shows low-nanomolar potency (paper-1, p.4).\n\n"
            "## Evidence From Multiple Papers\nPaper 1 reports 12 nM (paper-1, p.4).\n\n"
            "## Conflicts and How to Interpret Them\nNo comparative conflicts were detected from the extracted claims.\n\n"
            "## Bottom-Line Synthesis\nThe retrieved evidence supports low-nanomolar potency (paper-1, p.4)."
        ),
        "conflict_interpretations": [],
        "supporting_chunk_ids": ["paper-1::chunk-1"],
    }
    client = FakeOpenAIClient(parsed_output)
    synthesizer = Synthesizer(client=client, model="gpt-5-mini-2025-08-07")
    conflict = ConflictGroup(
        conflict_id="conflict::ic50_brd4_bd1::methodological_variation",
        property_name="IC50 (BRD4-BD1)",
        grouping_key="ic50::brd4-bd1",
        status=ConflictStatus.METHODOLOGICAL_VARIATION,
        participating_papers=["paper-1", "paper-2"],
        claim_ids=["paper-1::chunk-1::claim-1", "paper-2::chunk-2::claim-1"],
        reasoning="Assay context differs.",
    )

    synthesizer.synthesize(
        query="What is the IC50 of NVX-0228?",
        query_plan=build_query_plan(),
        claims=[build_claim()],
        conflict_groups=[conflict],
        selected_chunks=[build_chunk(content="NVX-0228 demonstrated an IC50 of 12 nM.")],
        retrieved_evidence=[],
        trace=build_trace(),
        output_dir=tmp_path,
    )

    prompt = client.responses.calls[0]["input"]
    assert "| claim_id | paper_id | paper_title | source_chunk_id | property_name | canonical_property | grouping_key | value_text |" in prompt
    assert "| conflict_id | property_name | grouping_key | status | reasoning | needs_more_retrieval | recommended_followup_queries |" in prompt
    assert "| paper-1::chunk-1::claim-1 | paper-1 | Paper 1 | paper-1::chunk-1 | IC50 | ic50 | ic50::brd4-bd1 | 12 nM" in prompt
    assert "| conflict::ic50_brd4_bd1::methodological_variation | IC50 (BRD4-BD1) | ic50::brd4-bd1 | methodological_variation | Assay context differs." in prompt


def test_synthesizer_rejects_duplicate_required_headings(tmp_path: Path):
    parsed_output = {
        "short_answer": "NVX-0228 shows low-nanomolar potency.",
        "narrative_markdown": (
            "## Question\nWhat is the IC50 of NVX-0228?\n\n"
            "## Short Answer\nNVX-0228 shows low-nanomolar potency.\n\n"
            "## Evidence From Multiple Papers\nPaper 1 reports 12 nM (paper-1, p.3).\n\n"
            "## Evidence From Multiple Papers\nPaper 2 reports 10 nM (paper-2, p.5).\n\n"
            "## Conflicts and How to Interpret Them\nNo comparative conflicts were detected from the extracted claims.\n\n"
            "## Bottom-Line Synthesis\nThe evidence supports low-nanomolar potency."
        ),
        "conflict_interpretations": [],
        "supporting_chunk_ids": ["paper-1::chunk-1"],
    }
    synthesizer = Synthesizer(client=FakeOpenAIClient(parsed_output), model="gpt-5-mini-2025-08-07")

    with pytest.raises(ValueError, match="duplicate heading"):
        synthesizer.synthesize(
            query="What is the IC50 of NVX-0228?",
            query_plan=build_query_plan(),
            claims=[build_claim()],
            conflict_groups=[],
            selected_chunks=[build_chunk(content="NVX-0228 demonstrated an IC50 of 12 nM.")],
            retrieved_evidence=[],
            trace=build_trace(),
            output_dir=tmp_path,
        )


def test_synthesis_instructions_prioritize_query_specific_sections():
    instructions = build_synthesis_instructions()

    assert "For potency queries, lead with IC50" in instructions
    assert "For mechanism queries, explicitly compare competing mechanisms" in instructions
