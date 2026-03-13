import numpy as np

from retrieval import (
    SECTION_PRIORS,
    build_retrieval_queries,
    extract_primary_entity,
    hierarchical_select_chunks,
    lexical_overlap_score,
    rank_chunks,
    rank_papers,
    section_prior_for,
)
from schema import EmbeddedCorpus, NormalizedChunk, PaperSummary


def test_section_prior_for_matches_prefix_sections():
    assert SECTION_PRIORS["discussion"] == 1.0
    assert section_prior_for("Discussion") == 1.0
    assert section_prior_for("Results - Clinical Safety") == 1.0
    assert section_prior_for("Abstract") == 0.8
    assert section_prior_for("Conclusion") == 0.9
    assert section_prior_for("Introduction") == 0.4
    assert section_prior_for("Methods - Crystallography") == 0.3


def test_section_prior_for_uses_preferred_sections_to_raise_relevant_sections():
    assert section_prior_for("Abstract", preferred_sections=["Abstract", "Results", "Discussion"]) == 1.0
    assert section_prior_for("Introduction", preferred_sections=["Abstract", "Results", "Discussion"]) == 0.4
    assert section_prior_for("Methods", preferred_sections=["Methods"]) == 1.0


def test_lexical_overlap_score_rewards_exact_keyword_overlap():
    query = "What is the IC50 of NVX-0228?"

    score_with_match = lexical_overlap_score(query, "NVX-0228 demonstrated an IC50 of 8.5 nM.")
    score_without_match = lexical_overlap_score(query, "The molecule showed improved oral bioavailability.")

    assert score_with_match > score_without_match
    assert score_with_match > 0.5
    assert score_without_match == 0.0


def test_lexical_overlap_score_uses_min_query_and_chunk_token_count():
    query = "What is the IC50 of NVX-0228 in AML?"
    document = "IC50 NVX 0228"

    score = lexical_overlap_score(query, document)

    assert score == 1.0


def test_rank_chunks_combines_dense_lexical_and_section_prior_scores():
    embedded = EmbeddedCorpus(
        chunks=[
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-1",
                chunk_type="text",
                section="Introduction",
                page=1,
                content="General background without the target metric.",
                retrieval_text="General background without the target metric.",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-2",
                chunk_type="text",
                section="Results - Biochemical Characterization",
                page=3,
                content="NVX-0228 demonstrated an IC50 of 8.5 nM in the assay.",
                retrieval_text="NVX-0228 demonstrated an IC50 of 8.5 nM in the assay.",
                paper_chunk_index=1,
            ),
        ],
        paper_summaries=[
            PaperSummary(
                summary_id="paper-1::summary",
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                summary_text="Paper 1 summary",
                source_chunk_ids=["chunk-1", "chunk-2"],
            )
        ],
        chunk_ids=["chunk-1", "chunk-2"],
        paper_summary_ids=["paper-1::summary"],
        chunk_matrix=np.asarray([[0.95, 0.0], [0.85, 0.0]], dtype=np.float32),
        paper_summary_matrix=np.asarray([[1.0, 0.0]], dtype=np.float32),
    )

    ranked = rank_chunks(
        queries=["What is the IC50 of NVX-0228?"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        selected_paper_ids={"paper-1"},
        top_chunks=2,
    )

    assert ranked[0]["chunk_id"] == "chunk-2"
    assert ranked[0]["dense_score"] > 0.8
    assert ranked[0]["lexical_score"] > ranked[1]["lexical_score"]
    assert ranked[0]["section_prior_score"] == 1.0
    assert ranked[1]["section_prior_score"] == 0.4
    assert ranked[0]["final_score"] > ranked[1]["final_score"]


def test_rank_chunks_uses_query_preferred_sections_when_provided():
    embedded = EmbeddedCorpus(
        chunks=[
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-1",
                chunk_type="text",
                section="Introduction",
                page=1,
                content="Moderate lexical overlap for the target query.",
                retrieval_text="Moderate lexical overlap for the target query.",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-2",
                chunk_type="text",
                section="Abstract",
                page=0,
                content="Moderate lexical overlap for the target query.",
                retrieval_text="Moderate lexical overlap for the target query.",
                paper_chunk_index=1,
            ),
        ],
        paper_summaries=[],
        chunk_ids=["chunk-1", "chunk-2"],
        paper_summary_ids=[],
        chunk_matrix=np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        paper_summary_matrix=np.empty((0, 2), dtype=np.float32),
    )

    without_preferences = rank_chunks(
        queries=["target query"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        selected_paper_ids={"paper-1"},
        top_chunks=2,
    )
    with_preferences = rank_chunks(
        queries=["target query"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        selected_paper_ids={"paper-1"},
        top_chunks=2,
        preferred_sections=["Abstract", "Results", "Discussion"],
    )

    assert without_preferences[0]["chunk_id"] == "chunk-2"
    assert with_preferences[0]["chunk_id"] == "chunk-2"
    assert with_preferences[0]["section_prior_score"] > without_preferences[0]["section_prior_score"]


def test_build_retrieval_queries_returns_short_distinct_variants():
    queries = build_retrieval_queries(
        query="What is the IC50 of NVX-0228?",
        follow_up_terms=["NVX-0228", "binding affinity", "assay", "selectivity panel"],
        must_have_properties=["IC50", "Kd", "selectivity"],
    )

    assert queries[0] == "What is the IC50 of NVX-0228?"
    assert "NVX-0228 IC50" in queries
    assert "NVX-0228 Kd" in queries
    assert "NVX-0228 selectivity" in queries
    assert "NVX-0228 NVX-0228" not in queries
    assert len(queries) == len(set(queries))


def test_build_retrieval_queries_does_not_double_prefix_terms_that_already_contain_entity():
    queries = build_retrieval_queries(
        query="What is the IC50 of NVX-0228?",
        follow_up_terms=["NVX-0228 IC50", "NVX0228", "binding assay"],
        must_have_properties=["IC50", "Kd"],
    )

    assert "NVX-0228 NVX-0228 IC50" not in queries
    assert "NVX-0228 IC50" in queries


def test_build_retrieval_queries_anchors_trial_properties_to_nct_id():
    queries = build_retrieval_queries(
        query="What trial results are reported for NCT05123456?",
        follow_up_terms=["NCT05123456", "clinical trial", "study results", "efficacy", "safety"],
        must_have_properties=["trial ID", "phase", "indication", "enrollment", "outcomes"],
    )

    assert extract_primary_entity("What trial results are reported for NCT05123456?") == "NCT05123456"
    assert "NCT05123456 trial ID" in queries
    assert "NCT05123456 phase" in queries
    assert "NCT05123456 outcomes" in queries
    assert "trial ID" not in queries
    assert "phase" not in queries
    assert "NCT05123456 NCT05123456" not in queries


def test_extract_primary_entity_supports_hyphenless_drug_like_tokens():
    assert extract_primary_entity("What is known about AZD1234 potency?") == "AZD1234"


def test_extract_primary_entity_preserves_existing_hyphenated_and_target_tokens():
    assert extract_primary_entity("What is the IC50 of NVX-0228?") == "NVX-0228"
    assert extract_primary_entity("What is BRD4 doing in this assay?") == "BRD4"


def test_rank_papers_uses_best_score_across_query_variants():
    embedded = EmbeddedCorpus(
        chunks=[],
        paper_summaries=[
            PaperSummary(
                summary_id="paper-1::summary",
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                summary_text="Paper 1 summary",
                source_chunk_ids=[],
            ),
            PaperSummary(
                summary_id="paper-2::summary",
                paper_id="paper-2",
                paper_title="Paper 2",
                publication_date="2023-06-15",
                journal="Journal B",
                sample_size=10,
                summary_text="Paper 2 summary",
                source_chunk_ids=[],
            ),
        ],
        chunk_ids=[],
        paper_summary_ids=["paper-1::summary", "paper-2::summary"],
        chunk_matrix=np.empty((0, 2), dtype=np.float32),
        paper_summary_matrix=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )

    ranked = rank_papers(
        queries=["paper 1 summary", "query two"],
        query_vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        embedded=embedded,
        top_papers=2,
    )

    assert len(ranked) == 2
    assert ranked[0]["final_score"] == 1.0
    assert ranked[0]["dense_score"] == 1.0
    assert ranked[0]["lexical_score"] == 1.0


def test_rank_papers_uses_lexical_signal_to_break_dense_ties():
    embedded = EmbeddedCorpus(
        chunks=[],
        paper_summaries=[
            PaperSummary(
                summary_id="paper-1::summary",
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                summary_text="Phase I study NCT05123456 showed updated enrollment and outcomes.",
                source_chunk_ids=[],
            ),
            PaperSummary(
                summary_id="paper-2::summary",
                paper_id="paper-2",
                paper_title="Paper 2",
                publication_date="2023-06-15",
                journal="Journal B",
                sample_size=10,
                summary_text="Phase I study of NVX-0228 reported clinical development outcomes.",
                source_chunk_ids=[],
            ),
        ],
        chunk_ids=[],
        paper_summary_ids=["paper-1::summary", "paper-2::summary"],
        chunk_matrix=np.empty((0, 2), dtype=np.float32),
        paper_summary_matrix=np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
    )

    ranked = rank_papers(
        queries=["What trial results are reported for NCT05123456?", "NCT05123456 outcomes"],
        query_vectors=np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        top_papers=2,
    )

    assert ranked[0]["paper_id"] == "paper-1"
    assert ranked[0]["dense_score"] == ranked[1]["dense_score"]
    assert ranked[0]["lexical_score"] > ranked[1]["lexical_score"]
    assert ranked[0]["final_score"] > ranked[1]["final_score"]


def test_hierarchical_select_chunks_limits_two_per_paper_and_keeps_three_papers():
    embedded = EmbeddedCorpus(
        chunks=[
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="p1-c1",
                chunk_type="text",
                section="Results",
                page=1,
                content="NVX-0228 IC50 result one",
                retrieval_text="NVX-0228 IC50 result one",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="p1-c2",
                chunk_type="text",
                section="Discussion",
                page=2,
                content="NVX-0228 selectivity result one",
                retrieval_text="NVX-0228 selectivity result one",
                paper_chunk_index=1,
            ),
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="p1-c3",
                chunk_type="text",
                section="Abstract",
                page=0,
                content="extra paper one chunk",
                retrieval_text="extra paper one chunk",
                paper_chunk_index=2,
            ),
            NormalizedChunk(
                paper_id="paper-2",
                paper_title="Paper 2",
                publication_date="2023-06-15",
                journal="Journal B",
                sample_size=10,
                chunk_id="p2-c1",
                chunk_type="text",
                section="Results",
                page=1,
                content="NVX-0228 Kd result two",
                retrieval_text="NVX-0228 Kd result two",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-2",
                paper_title="Paper 2",
                publication_date="2023-06-15",
                journal="Journal B",
                sample_size=10,
                chunk_id="p2-c2",
                chunk_type="text",
                section="Discussion",
                page=2,
                content="NVX-0228 potency discussion two",
                retrieval_text="NVX-0228 potency discussion two",
                paper_chunk_index=1,
            ),
            NormalizedChunk(
                paper_id="paper-3",
                paper_title="Paper 3",
                publication_date="2023-06-15",
                journal="Journal C",
                sample_size=10,
                chunk_id="p3-c1",
                chunk_type="text",
                section="Results",
                page=1,
                content="NVX-0228 assay result three",
                retrieval_text="NVX-0228 assay result three",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-4",
                paper_title="Paper 4",
                publication_date="2023-06-15",
                journal="Journal D",
                sample_size=10,
                chunk_id="p4-c1",
                chunk_type="text",
                section="Introduction",
                page=1,
                content="weak background four",
                retrieval_text="weak background four",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-4",
                paper_title="Paper 4",
                publication_date="2023-06-15",
                journal="Journal D",
                sample_size=10,
                chunk_id="p4-c2",
                chunk_type="text",
                section="Methods",
                page=2,
                content="weak methods four",
                retrieval_text="weak methods four",
                paper_chunk_index=1,
            ),
        ],
        paper_summaries=[
            PaperSummary(
                summary_id="paper-1::summary",
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                summary_text="paper one summary",
                source_chunk_ids=[],
            ),
            PaperSummary(
                summary_id="paper-2::summary",
                paper_id="paper-2",
                paper_title="Paper 2",
                publication_date="2023-06-15",
                journal="Journal B",
                sample_size=10,
                summary_text="paper two summary",
                source_chunk_ids=[],
            ),
            PaperSummary(
                summary_id="paper-3::summary",
                paper_id="paper-3",
                paper_title="Paper 3",
                publication_date="2023-06-15",
                journal="Journal C",
                sample_size=10,
                summary_text="paper three summary",
                source_chunk_ids=[],
            ),
            PaperSummary(
                summary_id="paper-4::summary",
                paper_id="paper-4",
                paper_title="Paper 4",
                publication_date="2023-06-15",
                journal="Journal D",
                sample_size=10,
                summary_text="paper four summary",
                source_chunk_ids=[],
            ),
        ],
        chunk_ids=["p1-c1", "p1-c2", "p1-c3", "p2-c1", "p2-c2", "p3-c1", "p4-c1", "p4-c2"],
        paper_summary_ids=["paper-1::summary", "paper-2::summary", "paper-3::summary", "paper-4::summary"],
        chunk_matrix=np.asarray(
            [
                [0.99, 0.0],
                [0.97, 0.0],
                [0.96, 0.0],
                [0.95, 0.0],
                [0.94, 0.0],
                [0.93, 0.0],
                [0.40, 0.0],
                [0.35, 0.0],
            ],
            dtype=np.float32,
        ),
        paper_summary_matrix=np.asarray(
            [
                [0.99, 0.0],
                [0.98, 0.0],
                [0.97, 0.0],
                [0.96, 0.0],
            ],
            dtype=np.float32,
        ),
    )

    top_papers = rank_papers(
        queries=["NVX-0228 IC50", "NVX-0228 Kd", "NVX-0228 selectivity"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        top_papers=4,
    )
    selected = hierarchical_select_chunks(
        queries=["NVX-0228 IC50", "NVX-0228 Kd", "NVX-0228 selectivity"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        top_paper_results=top_papers,
        top_chunks=8,
        max_chunks_per_paper=2,
        min_distinct_papers=3,
    )

    paper_counts: dict[str, int] = {}
    for item in selected:
        paper_counts[item["paper_id"]] = paper_counts.get(item["paper_id"], 0) + 1

    assert len(selected) >= 3
    assert len({item["paper_id"] for item in selected}) >= 3
    assert max(paper_counts.values()) <= 2
    assert paper_counts["paper-1"] == 2
    assert paper_counts["paper-2"] >= 1
    assert paper_counts["paper-3"] >= 1


def test_rank_chunks_prefers_chunks_that_cover_must_have_properties():
    embedded = EmbeddedCorpus(
        chunks=[
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-1",
                chunk_type="text",
                section="Results",
                page=1,
                content="Population pharmacokinetic modeling confirmed the exposure profile.",
                retrieval_text="Population pharmacokinetic modeling confirmed the exposure profile.",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-2",
                chunk_type="text",
                section="Results",
                page=2,
                content="NVX-0228 demonstrated an IC50 of 8.5 nM against BRD4-BD1.",
                retrieval_text="NVX-0228 demonstrated an IC50 of 8.5 nM against BRD4-BD1.",
                paper_chunk_index=1,
            ),
        ],
        paper_summaries=[],
        chunk_ids=["chunk-1", "chunk-2"],
        paper_summary_ids=[],
        chunk_matrix=np.asarray([[1.0, 0.0], [0.98, 0.0]], dtype=np.float32),
        paper_summary_matrix=np.empty((0, 2), dtype=np.float32),
    )

    ranked = rank_chunks(
        queries=["What is the IC50 of NVX-0228?"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        selected_paper_ids={"paper-1"},
        top_chunks=2,
        must_have_properties=["IC50", "Kd", "selectivity"],
    )

    assert ranked[0]["chunk_id"] == "chunk-2"
    assert ranked[0]["focus_score"] > ranked[1]["focus_score"]


def test_rank_chunks_penalizes_disallowed_targets_even_when_they_share_ic50_language():
    embedded = EmbeddedCorpus(
        chunks=[
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-off-target",
                chunk_type="text",
                section="Results",
                page=1,
                content="NVX-0228 showed IC50 of 4.2 uM for CYP3A4 inhibition in a metabolism assay.",
                retrieval_text="NVX-0228 showed IC50 of 4.2 uM for CYP3A4 inhibition in a metabolism assay.",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-on-target",
                chunk_type="text",
                section="Results",
                page=2,
                content="NVX-0228 demonstrated an IC50 of 8.5 nM against BRD4-BD1 with 85-fold selectivity over BD2.",
                retrieval_text="NVX-0228 demonstrated an IC50 of 8.5 nM against BRD4-BD1 with 85-fold selectivity over BD2.",
                paper_chunk_index=1,
            ),
        ],
        paper_summaries=[],
        chunk_ids=["chunk-off-target", "chunk-on-target"],
        paper_summary_ids=[],
        chunk_matrix=np.asarray([[1.0, 0.0], [0.97, 0.0]], dtype=np.float32),
        paper_summary_matrix=np.empty((0, 2), dtype=np.float32),
    )

    ranked = rank_chunks(
        queries=["What is the IC50 of NVX-0228?"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        selected_paper_ids={"paper-1"},
        top_chunks=2,
        must_have_properties=["IC50", "Kd", "selectivity"],
        focus_entities=["NVX-0228", "BRD4", "BD1", "BD2"],
        disallowed_targets=["CYP3A4"],
    )

    assert ranked[0]["chunk_id"] == "chunk-on-target"
    assert ranked[0]["target_penalty"] < ranked[1]["target_penalty"]
    assert ranked[0]["focus_score"] >= ranked[1]["focus_score"]


def test_hierarchical_select_chunks_accepts_focus_controls():
    embedded = EmbeddedCorpus(
        chunks=[
            NormalizedChunk(
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                chunk_id="chunk-1",
                chunk_type="text",
                section="Results",
                page=1,
                content="CYP3A4 inhibition IC50 for NVX-0228 was 4.2 uM.",
                retrieval_text="CYP3A4 inhibition IC50 for NVX-0228 was 4.2 uM.",
                paper_chunk_index=0,
            ),
            NormalizedChunk(
                paper_id="paper-2",
                paper_title="Paper 2",
                publication_date="2023-06-15",
                journal="Journal B",
                sample_size=10,
                chunk_id="chunk-2",
                chunk_type="text",
                section="Results",
                page=2,
                content="BRD4-BD1 IC50 of NVX-0228 was 8.5 nM.",
                retrieval_text="BRD4-BD1 IC50 of NVX-0228 was 8.5 nM.",
                paper_chunk_index=0,
            ),
        ],
        paper_summaries=[
            PaperSummary(
                summary_id="paper-1::summary",
                paper_id="paper-1",
                paper_title="Paper 1",
                publication_date="2023-06-15",
                journal="Journal A",
                sample_size=10,
                summary_text="paper one summary",
                source_chunk_ids=["chunk-1"],
            ),
            PaperSummary(
                summary_id="paper-2::summary",
                paper_id="paper-2",
                paper_title="Paper 2",
                publication_date="2023-06-15",
                journal="Journal B",
                sample_size=10,
                summary_text="paper two summary",
                source_chunk_ids=["chunk-2"],
            ),
        ],
        chunk_ids=["chunk-1", "chunk-2"],
        paper_summary_ids=["paper-1::summary", "paper-2::summary"],
        chunk_matrix=np.asarray([[1.0, 0.0], [0.99, 0.0]], dtype=np.float32),
        paper_summary_matrix=np.asarray([[1.0, 0.0], [0.99, 0.0]], dtype=np.float32),
    )

    selected = hierarchical_select_chunks(
        queries=["What is the IC50 of NVX-0228?"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedded=embedded,
        top_paper_results=[
            {"paper_id": "paper-1", "summary_id": "paper-1::summary", "final_score": 0.9},
            {"paper_id": "paper-2", "summary_id": "paper-2::summary", "final_score": 0.89},
        ],
        top_chunks=2,
        must_have_properties=["IC50", "Kd", "selectivity"],
        focus_entities=["NVX-0228", "BRD4", "BD1", "BD2"],
        disallowed_targets=["CYP3A4"],
    )

    assert selected[0]["chunk_id"] == "chunk-2"
