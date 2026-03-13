import json
from pathlib import Path

import pytest

from corpus import load_normalized_corpus


def test_load_normalized_corpus_creates_table_row_pseudo_chunks():
    data_dir = Path(__file__).resolve().parents[1] / "data"

    corpus = load_normalized_corpus(data_dir)

    assert len(corpus.chunks) == 60
    paper_id = "NVX-0228_Novel_BRD4_Inhibitor_2023"
    row_chunk = next(chunk for chunk in corpus.chunks if chunk.chunk_id == f"{paper_id}::chunk-6::row-0")
    assert row_chunk.chunk_type == "table_row"
    assert row_chunk.source_chunk_id == f"{paper_id}::chunk-6"
    assert row_chunk.table_row_index == 0
    assert "Tumor Type" in row_chunk.retrieval_text
    assert "AML | 12 | 4 | 5 | 3 | 33%" in row_chunk.retrieval_text


def test_load_normalized_corpus_builds_one_paper_summary_per_paper():
    data_dir = Path(__file__).resolve().parents[1] / "data"

    corpus = load_normalized_corpus(data_dir)

    assert len(corpus.paper_summaries) == 5
    paper_id = "NVX-0228_Updated_Phase1_Results_2025"
    summary = next(item for item in corpus.paper_summaries if item.paper_id == paper_id)
    assert summary.summary_id == f"{paper_id}::summary"
    assert "Safety and Efficacy of NVX-0228: Updated Phase I Results" in summary.summary_text
    assert "Abstract:" in summary.summary_text
    assert "Results:" in summary.summary_text
    assert "Discussion:" in summary.summary_text


def test_load_normalized_corpus_loads_valid_non_paper_filename_and_ignores_auxiliary_json(tmp_path):
    (tmp_path / "generation_template.json").write_text(
        json.dumps({"sections": ["intro"]}),
        encoding="utf-8",
    )
    (tmp_path / "custom_dataset.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "filename": "renamed-paper.pdf",
                    "title": "Custom Paper",
                    "publication_date": "2024-01-15",
                    "journal": "Journal X",
                },
                "chunks": [
                    {
                        "type": "text",
                        "content": "Custom results text.",
                        "section": "Results",
                        "page": 2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    corpus = load_normalized_corpus(tmp_path)

    assert [summary.paper_id for summary in corpus.paper_summaries] == ["renamed-paper"]
    assert corpus.chunks[0].paper_id == "renamed-paper"


def test_load_normalized_corpus_raises_for_duplicate_resolved_paper_ids(tmp_path):
    first_paper = {
        "metadata": {
            "filename": "duplicate-paper.pdf",
            "title": "Paper A",
            "publication_date": "2024-01-15",
            "journal": "Journal X",
        },
        "chunks": [
            {"type": "text", "content": "A", "section": "Results", "page": 1}
        ],
    }
    second_paper = {
        "metadata": {
            "filename": "duplicate-paper.pdf",
            "title": "Paper B",
            "publication_date": "2024-02-15",
            "journal": "Journal Y",
        },
        "chunks": [
            {"type": "text", "content": "B", "section": "Results", "page": 1}
        ],
    }
    (tmp_path / "first.json").write_text(json.dumps(first_paper), encoding="utf-8")
    (tmp_path / "second.json").write_text(json.dumps(second_paper), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate paper_id"):
        load_normalized_corpus(tmp_path)


def test_load_normalized_corpus_builds_summary_from_results_and_conclusion_sections(tmp_path):
    (tmp_path / "results_only.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "filename": "results-only.pdf",
                    "title": "Results Forward Paper",
                    "publication_date": "2024-01-15",
                    "journal": "Journal X",
                },
                "chunks": [
                    {
                        "type": "text",
                        "content": "Primary efficacy result.",
                        "section": "Results",
                        "page": 2,
                    },
                    {
                        "type": "text",
                        "content": "Overall conclusion text.",
                        "section": "Conclusion",
                        "page": 8,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    corpus = load_normalized_corpus(tmp_path)

    summary = corpus.paper_summaries[0]
    assert "Results:\nPrimary efficacy result." in summary.summary_text
    assert "Conclusion:\nOverall conclusion text." in summary.summary_text
    assert summary.source_chunk_ids == ["results-only::chunk-1", "results-only::chunk-2"]


def test_load_normalized_corpus_falls_back_to_first_two_text_chunks_for_summary(tmp_path):
    (tmp_path / "fallback.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "filename": "fallback-paper.pdf",
                    "title": "Fallback Paper",
                    "publication_date": "2024-01-15",
                    "journal": "Journal X",
                },
                "chunks": [
                    {
                        "type": "text",
                        "content": "Intro excerpt one.",
                        "section": "Background",
                        "page": 1,
                    },
                    {
                        "type": "text",
                        "content": "Intro excerpt two.",
                        "section": "Background",
                        "page": 2,
                    },
                    {
                        "type": "text",
                        "content": "Intro excerpt three.",
                        "section": "Background",
                        "page": 3,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    corpus = load_normalized_corpus(tmp_path)

    summary = corpus.paper_summaries[0]
    assert "Key excerpts:\nIntro excerpt one.\n\nIntro excerpt two." in summary.summary_text
    assert "Intro excerpt three." not in summary.summary_text
    assert summary.source_chunk_ids == ["fallback-paper::chunk-1", "fallback-paper::chunk-2"]
