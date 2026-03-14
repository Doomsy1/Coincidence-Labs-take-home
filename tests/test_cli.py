import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import cli
from cli import main, run_query, run_pipeline
from corpus import load_normalized_corpus
from embeddings import OpenAIEmbedder, build_embedded_corpus
from router import QueryPlan
from schema import NormalizedChunk


class FakeEmbeddingsAPI:
    def create(self, *, model: str, input: list[str]):
        class Response:
            data = [
                type("EmbeddingRow", (), {"index": index, "embedding": [float(index), float(len(text))]})
                for index, text in enumerate(input)
            ]

        return Response()


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.embeddings = FakeEmbeddingsAPI()


def test_run_pipeline_writes_outputs_directory_artifacts(tmp_path: Path):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir = tmp_path / "outputs"
    embedder = OpenAIEmbedder(
        client=FakeOpenAIClient(),
        model="text-embedding-3-small",
        batch_size=8,
    )

    manifest = run_pipeline(
        data_dir=data_dir,
        output_dir=output_dir,
        embedder=embedder,
        embedding_model="text-embedding-3-small",
    )

    assert manifest["chunk_count"] == 60
    assert manifest["paper_summary_count"] == 5
    assert (output_dir / "normalized_chunks.jsonl").exists()
    assert (output_dir / "paper_summaries.jsonl").exists()
    assert (output_dir / "embeddings.npz").exists()
    assert (output_dir / "manifest.json").exists()

    chunk_lines = (output_dir / "normalized_chunks.jsonl").read_text(encoding="utf-8").splitlines()
    summary_lines = (output_dir / "paper_summaries.jsonl").read_text(encoding="utf-8").splitlines()
    saved_manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    matrices = np.load(output_dir / "embeddings.npz")

    assert len(chunk_lines) == 60
    assert len(summary_lines) == 5
    assert saved_manifest["embedding_model"] == "text-embedding-3-small"
    assert tuple(matrices["chunk_matrix"].shape) == (60, 2)
    assert tuple(matrices["paper_summary_matrix"].shape) == (5, 2)
    assert matrices["chunk_ids"][0] == "NVX-0228_Novel_BRD4_Inhibitor_2023::chunk-1"


def test_run_pipeline_can_use_real_loader_with_default_output_paths(tmp_path: Path):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir = tmp_path / "outputs"
    corpus = load_normalized_corpus(data_dir)
    embedder = OpenAIEmbedder(
        client=FakeOpenAIClient(),
        model="text-embedding-3-small",
        batch_size=16,
    )

    manifest = run_pipeline(
        data_dir=data_dir,
        output_dir=output_dir,
        embedder=embedder,
        embedding_model="text-embedding-3-small",
    )

    assert manifest["chunk_count"] == len(corpus.chunks)
    assert manifest["paper_summary_count"] == len(corpus.paper_summaries)


def test_main_with_query_writes_query_results_artifact(tmp_path: Path, monkeypatch):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir = tmp_path / "outputs"

    class QueryFakeEmbedder(OpenAIEmbedder):
        def __init__(self) -> None:
            super().__init__(
                client=FakeOpenAIClient(),
                model="text-embedding-3-small",
                batch_size=8,
            )

        def embed_texts(self, texts):
            rows = []
            for text in texts:
                lowered = text.lower()
                score = 10.0 if "ic50" in lowered else 1.0
                rows.append([score, float(len(text))])
            return np.asarray(rows, dtype=np.float32)

    monkeypatch.setattr("cli.OpenAIEmbedder.from_config", lambda config: QueryFakeEmbedder())
    monkeypatch.setattr(
        "cli.QueryRouter.from_config",
        lambda config: type(
            "FakeRouter",
            (),
            {
                "model": "gpt-5-mini-2025-08-07",
                "plan_query": lambda self, query: QueryPlan(
                    category="potency",
                    must_have_properties=["IC50", "Kd", "selectivity"],
                    expected_units=["nM", "uM"],
                    preferred_sections=["Results", "Discussion"],
                    follow_up_terms=["binding affinity", "assay"],
                    comparison_rules=["IC50 values from different assay types are methodological_variation not direct_conflict"],
                )
            },
        )(),
    )
    monkeypatch.setattr(
        "cli.ClaimExtractor.from_config",
        lambda config: type(
            "FakeExtractor",
            (),
            {
                "model": "gpt-5-mini-2025-08-07",
                "extract_chunk_claims": lambda self, chunk, query=None, query_plan=None: type(
                    "Batch",
                    (),
                    {
                        "model_dump": lambda self_, mode="json": {
                            "chunk_id": chunk.chunk_id,
                            "paper_id": chunk.paper_id,
                            "paper_title": chunk.paper_title,
                            "section": chunk.section,
                            "page": chunk.page,
                            "chunk_type": chunk.chunk_type,
                            "claims": [
                                {
                                    "claim_id": f"{chunk.chunk_id}::claim-1",
                                    "paper_id": chunk.paper_id,
                                    "source_chunk_id": chunk.chunk_id,
                                    "claim_type": "ic50",
                                    "property_name": "IC50",
                                    "value_text": "12 nM",
                                    "value_numeric": 12.0,
                                    "value_min": None,
                                    "value_max": None,
                                    "comparator": "=",
                                    "units": "nM",
                                    "assay_type": "TR-FRET",
                                    "measurement_method": None,
                                    "species": "human",
                                    "trial_id": "NCT05123456",
                                    "trial_phase": "Phase I",
                                    "cohort": "dose-escalation",
                                    "timepoint": "day 1",
                                    "dose": "200 mg BID",
                                    "sample_size": 48,
                                    "numerator": None,
                                    "denominator": None,
                                    "confidence": None,
                                    "context_notes": None,
                                    "normalized_value": {
                                        "raw_text": "12 nM",
                                        "value": 12.0,
                                        "unit": "nM",
                                        "comparator": "=",
                                        "value_min": None,
                                        "value_max": None,
                                    },
                                    "nct_ids": ["NCT05123456"],
                                }
                            ],
                        }
                    },
                )(),
                "extract_chunks_claims": lambda self, chunks, query=None, query_plan=None: [
                    self.extract_chunk_claims(chunk, query=query, query_plan=query_plan) for chunk in chunks
                ],
            },
        )(),
    )
    monkeypatch.setattr(
        "cli.ConflictClassifier.from_config",
        lambda config: type(
            "FakeConflictClassifier",
            (),
            {
                "model": "gpt-5-mini-2025-08-07",
                "classify_conflicts": lambda self, claims: [
                    {
                        "conflict_id": "conflict::ic50::methodological_variation",
                        "property_name": "ic50",
                        "status": "methodological_variation",
                        "participating_papers": sorted({claim.paper_id for claim in claims}),
                        "claim_ids": [claim.claim_id for claim in claims if claim.property_name.lower() == "ic50"],
                        "reasoning": "IC50 values vary across assay context.",
                        "resolution_confidence": 0.84,
                        "needs_more_retrieval": False,
                        "recommended_followup_queries": [],
                    }
                ],
            },
        )(),
    )
    monkeypatch.setattr(
        "cli.Synthesizer.from_config",
        lambda config: type(
            "FakeSynthesizer",
            (),
            {
                "synthesize": lambda self, **kwargs: type(
                    "Artifact",
                    (),
                    {
                        "short_answer": "Reported IC50 values are low-nanomolar.",
                        "synthesis_model": "gpt-5-mini-2025-08-07",
                        "citation_count": 2,
                        "answer_package": {
                            "query": kwargs["query"],
                            "short_answer": "Reported IC50 values are low-nanomolar.",
                            "evidence": [],
                            "conflicts": [],
                            "synthesis": "## Question\nWhat is the IC50 of NVX-0228?",
                            "citations": [],
                            "trace_summary": {"step_count": 6},
                            "trace": [],
                        },
                        "model_dump": lambda self_, mode="json": {
                            "query": kwargs["query"],
                            "synthesis_model": "gpt-5-mini-2025-08-07",
                            "answer_markdown": "## Question\nWhat is the IC50 of NVX-0228?\n\n## Citations\npaper1 | Paper 1 | p.3",
                            "selected_chunk_ids": [chunk.chunk_id for chunk in kwargs["selected_chunks"]],
                            "supporting_chunk_ids": [kwargs["selected_chunks"][0].chunk_id],
                            "claim_count": len(kwargs["claims"]),
                            "conflict_count": len(kwargs["conflict_groups"]),
                            "citation_count": 2,
                            "answer_package": {
                                "query": kwargs["query"],
                                "short_answer": "Reported IC50 values are low-nanomolar.",
                                "evidence": [],
                                "conflicts": [],
                                "synthesis": "## Question\nWhat is the IC50 of NVX-0228?",
                                "citations": [],
                                "trace_summary": {"step_count": 6},
                                "trace": [],
                            },
                        },
                    },
                )()
            },
        )(),
    )

    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdout", stdout)

    exit_code = main(
        [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--env-file",
            ".env",
            "--query",
            "What is the IC50 of NVX-0228?",
        ]
    )

    query_payload = json.loads((output_dir / "query_results.json").read_text(encoding="utf-8"))
    claim_payload = json.loads((output_dir / "query_claims.json").read_text(encoding="utf-8"))
    conflict_payload = json.loads((output_dir / "query_conflicts.json").read_text(encoding="utf-8"))
    singleton_payload = json.loads((output_dir / "query_singletons.json").read_text(encoding="utf-8"))
    answer_payload = json.loads((output_dir / "query_answer.json").read_text(encoding="utf-8"))
    trace_payload = json.loads((output_dir / "trace.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert query_payload["query"] == "What is the IC50 of NVX-0228?"
    assert query_payload["query_plan"]["category"] == "potency"
    assert query_payload["query_plan"]["must_have_properties"] == ["IC50", "Kd", "selectivity"]
    assert isinstance(query_payload["retrieval_queries"], list)
    assert len(query_payload["retrieval_queries"]) >= 3
    assert "What is the IC50 of NVX-0228?" in query_payload["retrieval_queries"]
    assert len(query_payload["top_papers"]) == 4
    assert len(query_payload["top_chunks"]) == 8
    assert len({item["paper_id"] for item in query_payload["top_chunks"]}) >= 3
    assert query_payload["claim_summary"]["claims_artifact"] == "query_claims.json"
    assert query_payload["claim_summary"]["claim_count"] == 8
    assert query_payload["conflict_summary"]["conflict_count"] == 1
    assert query_payload["conflict_summary"]["statuses"] == {"methodological_variation": 1}
    assert query_payload["conflict_summary"]["conflicts_artifact"] == "query_conflicts.json"
    assert query_payload["singleton_summary"]["singleton_count"] == 0
    assert query_payload["singleton_summary"]["singletons_artifact"] == "query_singletons.json"
    assert query_payload["answer_summary"]["short_answer"] == "Reported IC50 values are low-nanomolar."
    assert query_payload["answer_summary"]["answer_artifact"] == "query_answer.json"
    assert query_payload["answer_summary"]["markdown_artifact"] == "query_answer.md"
    assert query_payload["answer_summary"]["citation_count"] == 2
    assert query_payload["answer_summary"]["synthesis_model"] == "gpt-5-mini-2025-08-07"
    assert query_payload["trace_artifact"] == "trace.json"
    assert query_payload["trace_summary"]["event_count"] == 9
    assert query_payload["trace_summary"]["steps"] == [
        "query_received",
        "query_planned",
        "papers_ranked",
        "chunks_selected_initial",
        "claims_extracted",
        "conflicts_grouped",
        "adaptive_retrieval_skipped",
        "chunks_selected_followup",
        "final_synthesis_generated",
    ]
    assert query_payload["trace_summary"]["skipped_steps"] == [
        "adaptive_retrieval_skipped",
        "chunks_selected_followup",
    ]
    assert query_payload["trace_summary"]["models_used"] == [
        "gpt-5-mini-2025-08-07",
        "text-embedding-3-small",
    ]
    assert claim_payload["extraction_model"] == "gpt-5-mini-2025-08-07"
    assert len(claim_payload["batches"]) == 8
    assert conflict_payload["classification_model"] == "gpt-5-mini-2025-08-07"
    assert len(conflict_payload["conflicts"]) == 1
    assert singleton_payload["singleton_count"] == 0
    assert singleton_payload["singletons"] == []
    assert answer_payload["answer_package"]["query"] == "What is the IC50 of NVX-0228?"
    assert answer_payload["answer_package"]["trace_summary"]["step_count"] == 9
    assert answer_payload["citation_count"] == 2
    assert (output_dir / "query_answer.md").exists()
    assert (output_dir / "trace.json").exists()
    assert len(trace_payload) == 9
    assert [event["step"] for event in trace_payload] == [
        "query_received",
        "query_planned",
        "papers_ranked",
        "chunks_selected_initial",
        "claims_extracted",
        "conflicts_grouped",
        "adaptive_retrieval_skipped",
        "chunks_selected_followup",
        "final_synthesis_generated",
    ]
    assert trace_payload[4]["outputs"]["claims_artifact"] == "query_claims.json"
    assert trace_payload[5]["outputs"]["conflicts_artifact"] == "query_conflicts.json"
    assert trace_payload[5]["outputs"]["singletons_artifact"] == "query_singletons.json"
    assert trace_payload[6]["outputs"]["reason"] == "adaptive retrieval not triggered"
    assert trace_payload[7]["outputs"]["reason"] == "adaptive retrieval not triggered"
    assert "dense_score" in query_payload["top_chunks"][0]
    assert "lexical_score" in query_payload["top_chunks"][0]
    assert "section_prior_score" in query_payload["top_chunks"][0]
    assert "final_score" in query_payload["top_chunks"][0]
    assert "What is the IC50 of NVX-0228?" in stdout.getvalue()


def test_main_without_query_reuses_cached_artifacts_without_loading_config(monkeypatch):
    manifest = {
        "created_at": "2026-03-13T00:00:00+00:00",
        "data_dir": "data",
        "output_dir": "outputs",
        "embedding_model": "text-embedding-3-small",
        "chunk_count": 60,
        "paper_summary_count": 5,
        "chunk_matrix_shape": [60, 1536],
        "paper_summary_matrix_shape": [5, 1536],
        "artifacts": {
            "normalized_chunks": "normalized_chunks.jsonl",
            "paper_summaries": "paper_summaries.jsonl",
            "embeddings": "embeddings.npz",
        },
    }

    def fail_from_env(_env_file=".env"):
        raise AssertionError("AppConfig.from_env should not be called when no query is requested")

    monkeypatch.setattr("cli.AppConfig.from_env", fail_from_env)
    monkeypatch.setattr("cli._build_pipeline_artifacts", lambda **kwargs: (manifest, object()))

    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdout", stdout)

    exit_code = main(["--output-dir", "outputs"])

    assert exit_code == 0
    assert json.loads(stdout.getvalue()) == {"manifest": manifest}


def test_run_query_does_not_trace_final_synthesis_when_query_results_write_fails(tmp_path: Path, monkeypatch):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir = tmp_path / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    class QueryFakeEmbedder(OpenAIEmbedder):
        def __init__(self) -> None:
            super().__init__(
                client=FakeOpenAIClient(),
                model="text-embedding-3-small",
                batch_size=8,
            )

        def embed_texts(self, texts):
            rows = []
            for text in texts:
                lowered = text.lower()
                score = 10.0 if "ic50" in lowered else 1.0
                rows.append([score, float(len(text))])
            return np.asarray(rows, dtype=np.float32)

    class FakeRouter:
        model = "gpt-5-mini-2025-08-07"

        def plan_query(self, query):
            return QueryPlan(
                category="potency",
                must_have_properties=["IC50", "Kd", "selectivity"],
                expected_units=["nM", "uM"],
                preferred_sections=["Results", "Discussion"],
                follow_up_terms=["binding affinity", "assay"],
                comparison_rules=["IC50 values from different assay types are methodological_variation not direct_conflict"],
            )

    class FakeExtractor:
        model = "gpt-5-mini-2025-08-07"

        def extract_chunks_claims(self, chunks, query=None, query_plan=None):
            return []

    class FakeConflictClassifier:
        model = "gpt-5-mini-2025-08-07"

        def classify_conflicts(self, claims):
            return []

    embedder = QueryFakeEmbedder()
    corpus = load_normalized_corpus(data_dir)
    embedded = build_embedded_corpus(
        chunks=corpus.chunks,
        paper_summaries=corpus.paper_summaries,
        embedder=embedder,
    )

    original_write_text = Path.write_text

    def failing_write_text(self, data, *args, **kwargs):
        if self.name == "query_results.json":
            raise OSError("query results write failed")
        return original_write_text(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_write_text)

    with pytest.raises(OSError, match="query results write failed"):
        run_query(
            embedded=embedded,
            embedder=embedder,
            router=FakeRouter(),
            extractor=FakeExtractor(),
            conflict_classifier=FakeConflictClassifier(),
            synthesizer=None,
            query="What is the IC50 of NVX-0228?",
            output_dir=output_dir,
        )

    trace_payload = json.loads((output_dir / "trace.json").read_text(encoding="utf-8"))
    assert "final_synthesis_generated" not in [event["step"] for event in trace_payload]


def test_run_query_filters_off_target_claims_before_conflicts_and_synthesis(tmp_path: Path):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir = tmp_path / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    class QueryFakeEmbedder(OpenAIEmbedder):
        def __init__(self) -> None:
            super().__init__(
                client=FakeOpenAIClient(),
                model="text-embedding-3-small",
                batch_size=8,
            )

        def embed_texts(self, texts):
            return np.asarray([[1.0, float(len(text))] for text in texts], dtype=np.float32)

    class FakeRouter:
        model = "gpt-5-mini-2025-08-07"

        def plan_query(self, query):
            return QueryPlan(
                category="potency",
                must_have_properties=["IC50", "Kd", "selectivity"],
                expected_units=["nM", "uM"],
                preferred_sections=["Results", "Discussion"],
                follow_up_terms=["binding affinity"],
                comparison_rules=["IC50 values from different assay types are methodological_variation"],
                focus_entities=["NVX-0228", "BRD4", "BD1", "BD2"],
                disallowed_targets=["CYP3A4"],
                adaptive_query_templates=[],
            )

    class FakeExtractor:
        model = "gpt-5-mini-2025-08-07"

        def extract_chunks_claims(self, chunks, query=None, query_plan=None):
            return [
                {
                    "chunk_id": chunks[0].chunk_id,
                    "paper_id": chunks[0].paper_id,
                    "paper_title": chunks[0].paper_title,
                    "section": chunks[0].section,
                    "page": chunks[0].page,
                    "chunk_type": chunks[0].chunk_type,
                    "claims": [
                        {
                            "claim_id": f"{chunks[0].chunk_id}::claim-1",
                            "paper_id": chunks[0].paper_id,
                            "source_chunk_id": chunks[0].chunk_id,
                            "claim_type": "ic50",
                            "property_name": "IC50 (CYP3A4 inhibition)",
                            "value_text": "4.2 uM",
                            "target_name": "CYP3A4",
                            "nct_ids": [],
                        },
                        {
                            "claim_id": f"{chunks[0].chunk_id}::claim-2",
                            "paper_id": chunks[0].paper_id,
                            "source_chunk_id": chunks[0].chunk_id,
                            "claim_type": "ic50",
                            "property_name": "IC50 (BRD4-BD1)",
                            "value_text": "8.5 nM",
                            "target_name": "BRD4",
                            "target_domain": "BD1",
                            "nct_ids": [],
                        },
                    ],
                }
            ]

    class FakeConflictClassifier:
        model = "gpt-5-mini-2025-08-07"

        def classify_conflicts(self, claims):
            return []

    class FakeSynthesizer:
        def synthesize(self, **kwargs):
            return {
                "query": kwargs["query"],
                "synthesis_model": "gpt-5-mini-2025-08-07",
                "answer_markdown": "## Question\nWhat is the IC50 of NVX-0228?\n\n## Citations\npaper | title | p.2",
                "selected_chunk_ids": [chunk.chunk_id for chunk in kwargs["selected_chunks"]],
                "supporting_chunk_ids": [],
                "claim_count": len(kwargs["claims"]),
                "conflict_count": len(kwargs["conflict_groups"]),
                "citation_count": 0,
                "answer_package": {
                    "query": kwargs["query"],
                    "short_answer": "8.5 nM against BRD4-BD1.",
                    "evidence": [],
                    "conflicts": [],
                    "synthesis": "## Question\nWhat is the IC50 of NVX-0228?",
                    "citations": [],
                    "trace_summary": {},
                    "trace": [],
                },
            }

    corpus = load_normalized_corpus(data_dir)
    embedded = build_embedded_corpus(
        chunks=corpus.chunks,
        paper_summaries=corpus.paper_summaries,
        embedder=QueryFakeEmbedder(),
    )

    result = run_query(
        embedded=embedded,
        embedder=QueryFakeEmbedder(),
        router=FakeRouter(),
        extractor=FakeExtractor(),
        conflict_classifier=FakeConflictClassifier(),
        synthesizer=FakeSynthesizer(),
        query="What is the IC50 of NVX-0228?",
        output_dir=output_dir,
        top_papers=1,
        top_chunks=1,
    )

    claim_payload = json.loads((output_dir / "query_claims.json").read_text(encoding="utf-8"))

    assert result["claim_summary"]["claim_count"] == 1
    assert result["claim_summary"]["raw_claim_count"] == 2
    assert result["claim_summary"]["dropped_claim_count"] == 1
    assert claim_payload["claim_count"] == 1
    assert claim_payload["batches"][0]["claims"][0]["property_name"] == "IC50 (BRD4-BD1)"


def test_run_query_triggers_one_followup_retrieval_pass_for_direct_conflicts(
    tmp_path: Path,
    monkeypatch,
):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_chunk = SimpleNamespace(
        chunk_id="paper-1::chunk-1",
        paper_id="paper-1",
        paper_title="Paper 1",
        section="Results",
        page=1,
        chunk_type="text",
        content="NVX-0228 binds competitively to BRD4-BD1.",
        retrieval_text="NVX-0228 binds competitively to BRD4-BD1.",
    )
    followup_chunk = SimpleNamespace(
        chunk_id="paper-2::chunk-7",
        paper_id="paper-2",
        paper_title="Paper 2",
        section="Discussion",
        page=4,
        chunk_type="text",
        content="Orthogonal data suggests an allosteric component for BRD4-BD1 binding.",
        retrieval_text="Orthogonal data suggests an allosteric component for BRD4-BD1 binding.",
    )
    embedded = SimpleNamespace(chunks=[initial_chunk, followup_chunk])

    class FakeEmbedder:
        model = "text-embedding-3-small"

        def embed_texts(self, texts):
            return np.asarray([[float(index + 1), float(len(text))] for index, text in enumerate(texts)], dtype=np.float32)

    class FakeRouter:
        model = "gpt-5-mini-2025-08-07"

        def plan_query(self, query):
            return QueryPlan(
                category="mechanism",
                must_have_properties=["mechanism of action", "binding mode"],
                expected_units=[],
                preferred_sections=["Results", "Discussion"],
                follow_up_terms=["binding mode"],
                comparison_rules=["competitive and allosteric claims can be direct_conflict"],
                focus_entities=["NVX-0228", "BRD4", "BD1"],
                disallowed_targets=["CYP3A4"],
                adaptive_query_templates=["orthogonal binding assay BRD4 BD1"],
            )

    class FakeExtractor:
        model = "gpt-5-mini-2025-08-07"

        def extract_chunks_claims(self, chunks, query=None, query_plan=None):
            batches = []
            for chunk in chunks:
                if chunk.chunk_id == "paper-1::chunk-1":
                    claims = [
                        {
                            "claim_id": "paper-1::chunk-1::claim-1",
                            "paper_id": chunk.paper_id,
                            "source_chunk_id": chunk.chunk_id,
                            "claim_type": "mechanism",
                            "property_name": "Mechanism of action (BRD4-BD1)",
                            "value_text": "competitive inhibition",
                            "target_name": "BRD4",
                            "target_domain": "BD1",
                            "nct_ids": [],
                        }
                    ]
                else:
                    claims = [
                        {
                            "claim_id": "paper-2::chunk-7::claim-1",
                            "paper_id": chunk.paper_id,
                            "source_chunk_id": chunk.chunk_id,
                            "claim_type": "mechanism",
                            "property_name": "Mechanism of action (BRD4-BD1)",
                            "value_text": "allosteric modulation",
                            "target_name": "BRD4",
                            "target_domain": "BD1",
                            "nct_ids": [],
                        }
                    ]
                batches.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "paper_id": chunk.paper_id,
                        "paper_title": chunk.paper_title,
                        "section": chunk.section,
                        "page": chunk.page,
                        "chunk_type": chunk.chunk_type,
                        "claims": claims,
                    }
                )
            return batches

    class FakeConflictClassifier:
        model = "gpt-5-mini-2025-08-07"

        def __init__(self):
            self.calls = 0

        def classify_conflicts(self, claims):
            self.calls += 1
            if self.calls == 1:
                return [
                    {
                        "conflict_id": "conflict::mechanism::direct_conflict",
                        "property_name": "mechanism of action (brd4-bd1)",
                        "status": "direct_conflict",
                        "participating_papers": ["paper-1", "paper-2"],
                        "claim_ids": [claim.claim_id for claim in claims],
                        "reasoning": "The initial evidence indicates a competitive versus allosteric disagreement.",
                        "resolution_confidence": 0.62,
                        "needs_more_retrieval": True,
                        "recommended_followup_queries": ["orthogonal BRD4 BD1 binding mode assay"],
                    }
                ]
            return [
                {
                    "conflict_id": "conflict::mechanism::methodological_variation",
                    "property_name": "mechanism of action (brd4-bd1)",
                    "status": "methodological_variation",
                    "participating_papers": sorted({claim.paper_id for claim in claims}),
                    "claim_ids": [claim.claim_id for claim in claims],
                    "reasoning": "The disagreement is now better explained by assay context differences.",
                    "resolution_confidence": 0.84,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                }
            ]

    class FakeSynthesizer:
        def synthesize(self, **kwargs):
            return {
                "query": kwargs["query"],
                "synthesis_model": "gpt-5-mini-2025-08-07",
                "answer_markdown": "## Question\nWhat is the mechanism of action of NVX-0228?\n\n## Citations\npaper | title | p.2",
                "selected_chunk_ids": [chunk.chunk_id for chunk in kwargs["selected_chunks"]],
                "supporting_chunk_ids": [kwargs["selected_chunks"][0].chunk_id],
                "claim_count": len(kwargs["claims"]),
                "conflict_count": len(kwargs["conflict_groups"]),
                "citation_count": 1,
                "answer_package": {
                    "query": kwargs["query"],
                    "short_answer": "The evidence suggests context-dependent BRD4-BD1 binding behavior.",
                    "evidence": [],
                    "conflicts": [],
                    "synthesis": "## Question\nWhat is the mechanism of action of NVX-0228?",
                    "citations": [],
                    "trace_summary": {},
                    "trace": [],
                },
            }

    rank_calls = {"count": 0}
    chunk_calls = {"count": 0}

    def fake_rank_papers(**kwargs):
        rank_calls["count"] += 1
        if rank_calls["count"] == 1:
            return [{"paper_id": "paper-1", "summary_id": "paper-1::summary", "final_score": 0.95}]
        return [{"paper_id": "paper-2", "summary_id": "paper-2::summary", "final_score": 0.92}]

    def fake_hierarchical_select_chunks(**kwargs):
        chunk_calls["count"] += 1
        if chunk_calls["count"] == 1:
            return [
                {
                    "chunk_id": "paper-1::chunk-1",
                    "paper_id": "paper-1",
                    "section": "Results",
                    "dense_score": 0.91,
                    "lexical_score": 0.83,
                    "section_prior_score": 1.0,
                    "final_score": 0.89,
                }
            ]
        return [
            {
                "chunk_id": "paper-2::chunk-7",
                "paper_id": "paper-2",
                "section": "Discussion",
                "dense_score": 0.88,
                "lexical_score": 0.8,
                "section_prior_score": 0.95,
                "final_score": 0.86,
            }
        ]

    monkeypatch.setattr("cli.rank_papers", fake_rank_papers)
    monkeypatch.setattr("cli.hierarchical_select_chunks", fake_hierarchical_select_chunks)

    result = run_query(
        embedded=embedded,
        embedder=FakeEmbedder(),
        router=FakeRouter(),
        extractor=FakeExtractor(),
        conflict_classifier=FakeConflictClassifier(),
        synthesizer=FakeSynthesizer(),
        query="What is the mechanism of action of NVX-0228?",
        output_dir=output_dir,
        top_papers=1,
        top_chunks=1,
    )

    trace_payload = json.loads((output_dir / "trace.json").read_text(encoding="utf-8"))
    conflict_payload = json.loads((output_dir / "query_conflicts.json").read_text(encoding="utf-8"))
    claim_payload = json.loads((output_dir / "query_claims.json").read_text(encoding="utf-8"))

    assert "adaptive_retrieval_started" in [event["step"] for event in trace_payload]
    assert trace_payload[6]["outputs"]["status"] == "triggered"
    assert trace_payload[7]["outputs"]["selected_chunk_ids"] == ["paper-2::chunk-7"]


def test_should_trigger_adaptive_retrieval_for_direct_conflict_even_without_llm_flag():
    conflicts = [
        {
            "conflict_id": "conflict::binding_mode::direct_conflict",
            "property_name": "Binding mode (BRD4-BD1)",
            "grouping_key": "binding_mode::brd4-bd1",
            "status": "direct_conflict",
            "participating_papers": ["paper-1", "paper-2"],
            "claim_ids": ["claim-1", "claim-2"],
            "reasoning": "Competitive and allosteric claims directly conflict.",
            "resolution_confidence": 0.99,
            "needs_more_retrieval": False,
            "recommended_followup_queries": [],
        }
    ]

    assert cli._should_trigger_adaptive_retrieval([cli._coerce_conflict_group(item) for item in conflicts]) is True


def test_should_trigger_adaptive_retrieval_for_low_confidence_methodological_variation():
    conflicts = [
        {
            "conflict_id": "conflict::ic50_brd4_bd1::methodological_variation",
            "property_name": "IC50 (BRD4-BD1)",
            "grouping_key": "ic50::brd4-bd1",
            "status": "methodological_variation",
            "participating_papers": ["paper-1", "paper-2"],
            "claim_ids": ["claim-1", "claim-2"],
            "reasoning": "Assay context differs.",
            "resolution_confidence": 0.84,
            "needs_more_retrieval": False,
            "recommended_followup_queries": [],
        }
    ]

    assert cli._should_trigger_adaptive_retrieval([cli._coerce_conflict_group(item) for item in conflicts]) is True


def test_should_not_trigger_adaptive_retrieval_only_because_llm_requested_more_retrieval():
    conflicts = [
        {
            "conflict_id": "conflict::enrollment::agreement",
            "property_name": "Enrollment",
            "grouping_key": "enrollment::phase-i",
            "status": "agreement",
            "participating_papers": ["paper-1", "paper-5"],
            "claim_ids": ["claim-1", "claim-2"],
            "reasoning": "The enrollment counts agree.",
            "resolution_confidence": 0.91,
            "needs_more_retrieval": True,
            "recommended_followup_queries": ["updated enrollment"],
        }
    ]

    assert cli._should_trigger_adaptive_retrieval([cli._coerce_conflict_group(item) for item in conflicts]) is False


def test_run_pipeline_reuses_existing_artifacts_without_reembedding(tmp_path: Path):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir = tmp_path / "outputs"

    class CountingEmbedder(OpenAIEmbedder):
        def __init__(self) -> None:
            super().__init__(
                client=FakeOpenAIClient(),
                model="text-embedding-3-small",
                batch_size=8,
            )
            self.embed_calls = 0

        def embed_texts(self, texts):
            self.embed_calls += 1
            return np.asarray(
                [[float(index), float(len(text))] for index, text in enumerate(texts)],
                dtype=np.float32,
            )

    embedder = CountingEmbedder()

    first_manifest = run_pipeline(
        data_dir=data_dir,
        output_dir=output_dir,
        embedder=embedder,
        embedding_model="text-embedding-3-small",
    )
    first_call_count = embedder.embed_calls

    second_manifest = run_pipeline(
        data_dir=data_dir,
        output_dir=output_dir,
        embedder=embedder,
        embedding_model="text-embedding-3-small",
    )

    assert first_manifest["chunk_count"] == second_manifest["chunk_count"]
    assert embedder.embed_calls == first_call_count


def test_run_query_performs_one_followup_retrieval_when_conflict_requires_more_evidence(
    tmp_path: Path,
    monkeypatch,
):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    class QueryFakeEmbedder(OpenAIEmbedder):
        def __init__(self) -> None:
            super().__init__(
                client=FakeOpenAIClient(),
                model="text-embedding-3-small",
                batch_size=8,
            )

        def embed_texts(self, texts):
            return np.asarray([[1.0, float(len(text))] for text in texts], dtype=np.float32)

    class FakeRouter:
        model = "gpt-5-mini-2025-08-07"

        def plan_query(self, query):
            return QueryPlan(
                category="mechanism",
                must_have_properties=["mechanism of action", "binding mode"],
                expected_units=[],
                preferred_sections=["Results", "Discussion"],
                follow_up_terms=["binding mode"],
                comparison_rules=["competitive and allosteric claims can be direct_conflict"],
                focus_entities=["NVX-0228", "BRD4", "BD1"],
                disallowed_targets=["CYP3A4"],
                adaptive_query_templates=["structural evidence for NVX-0228 BRD4 binding mode"],
            )

    chunk_initial_a = NormalizedChunk(
        paper_id="paper-1",
        paper_title="Paper 1",
        publication_date="2024-01-01",
        journal="Journal A",
        sample_size=12,
        chunk_id="paper-1::chunk-1",
        chunk_type="text",
        section="Results",
        page=1,
        content="NVX-0228 acts competitively at BRD4 BD1.",
        retrieval_text="NVX-0228 acts competitively at BRD4 BD1.",
        paper_chunk_index=0,
    )
    chunk_initial_b = NormalizedChunk(
        paper_id="paper-2",
        paper_title="Paper 2",
        publication_date="2024-02-01",
        journal="Journal B",
        sample_size=10,
        chunk_id="paper-2::chunk-1",
        chunk_type="text",
        section="Discussion",
        page=2,
        content="NVX-0228 acts allosterically at BRD4 BD1.",
        retrieval_text="NVX-0228 acts allosterically at BRD4 BD1.",
        paper_chunk_index=0,
    )
    chunk_followup = NormalizedChunk(
        paper_id="paper-3",
        paper_title="Paper 3",
        publication_date="2024-03-01",
        journal="Journal C",
        sample_size=8,
        chunk_id="paper-3::chunk-1",
        chunk_type="text",
        section="Results",
        page=3,
        content="A co-crystal structure supports competitive binding at BRD4 BD1.",
        retrieval_text="A co-crystal structure supports competitive binding at BRD4 BD1.",
        paper_chunk_index=0,
    )
    embedded = type(
        "Embedded",
        (),
        {"chunks": [chunk_initial_a, chunk_initial_b, chunk_followup], "paper_summaries": []},
    )()

    top_chunk_calls = {"count": 0}

    def fake_rank_papers(*, queries, query_vectors, embedded, top_papers):
        return [
            {"paper_id": "paper-1", "summary_id": "paper-1::summary", "final_score": 0.9},
            {"paper_id": "paper-2", "summary_id": "paper-2::summary", "final_score": 0.8},
        ]

    def fake_hierarchical_select_chunks(
        *,
        queries,
        query_vectors,
        embedded,
        top_paper_results,
        top_chunks,
        preferred_sections,
        must_have_properties,
        focus_entities,
        disallowed_targets,
    ):
        top_chunk_calls["count"] += 1
        if top_chunk_calls["count"] == 1:
            return [
                {
                    "chunk_id": chunk_initial_a.chunk_id,
                    "paper_id": chunk_initial_a.paper_id,
                    "section": chunk_initial_a.section,
                    "dense_score": 0.9,
                    "lexical_score": 0.8,
                    "section_prior_score": 1.0,
                    "final_score": 0.88,
                },
                {
                    "chunk_id": chunk_initial_b.chunk_id,
                    "paper_id": chunk_initial_b.paper_id,
                    "section": chunk_initial_b.section,
                    "dense_score": 0.85,
                    "lexical_score": 0.75,
                    "section_prior_score": 0.9,
                    "final_score": 0.82,
                },
            ]
        return [
            {
                "chunk_id": chunk_followup.chunk_id,
                "paper_id": chunk_followup.paper_id,
                "section": chunk_followup.section,
                "dense_score": 0.92,
                "lexical_score": 0.81,
                "section_prior_score": 1.0,
                "final_score": 0.9,
            }
        ]

    monkeypatch.setattr(cli, "rank_papers", fake_rank_papers)
    monkeypatch.setattr(cli, "hierarchical_select_chunks", fake_hierarchical_select_chunks)

    class FakeExtractor:
        model = "gpt-5-mini-2025-08-07"

        def extract_chunks_claims(self, chunks, query=None, query_plan=None):
            batches = []
            for chunk in chunks:
                if chunk.chunk_id == chunk_initial_a.chunk_id:
                    value_text = "competitive inhibition"
                elif chunk.chunk_id == chunk_initial_b.chunk_id:
                    value_text = "allosteric modulation"
                else:
                    value_text = "competitive inhibition supported by co-crystal structure"
                batches.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "paper_id": chunk.paper_id,
                        "paper_title": chunk.paper_title,
                        "section": chunk.section,
                        "page": chunk.page,
                        "chunk_type": chunk.chunk_type,
                        "claims": [
                            {
                                "claim_id": f"{chunk.chunk_id}::claim-1",
                                "paper_id": chunk.paper_id,
                                "source_chunk_id": chunk.chunk_id,
                                "claim_type": "mechanism",
                                "property_name": "Mechanism of action (BRD4 BD1)",
                                "value_text": value_text,
                                "target_name": "BRD4",
                                "target_domain": "BD1",
                                "nct_ids": [],
                            }
                        ],
                    }
                )
            return batches

    class FakeConflictClassifier:
        model = "gpt-5-mini-2025-08-07"

        def classify_conflicts(self, claims):
            if len(claims) == 2:
                return [
                    {
                        "conflict_id": "conflict::mechanism::direct_conflict",
                        "property_name": "mechanism of action (brd4 bd1)",
                        "status": "direct_conflict",
                        "participating_papers": ["paper-1", "paper-2"],
                        "claim_ids": [claim.claim_id for claim in claims],
                        "reasoning": "Competitive and allosteric claims conflict.",
                        "resolution_confidence": 0.65,
                        "needs_more_retrieval": True,
                        "recommended_followup_queries": ["co-crystal structure NVX-0228 BRD4 BD1"],
                    }
                ]
            return [
                {
                    "conflict_id": "conflict::mechanism::methodological_variation",
                    "property_name": "mechanism of action (brd4 bd1)",
                    "status": "methodological_variation",
                    "participating_papers": sorted({claim.paper_id for claim in claims}),
                    "claim_ids": [claim.claim_id for claim in claims],
                    "reasoning": "Follow-up structural evidence supports competitive binding and reframes the disagreement.",
                    "resolution_confidence": 0.82,
                    "needs_more_retrieval": False,
                    "recommended_followup_queries": [],
                }
            ]

    class FakeSynthesizer:
        def synthesize(self, **kwargs):
            return {
                "query": kwargs["query"],
                "synthesis_model": "gpt-5-mini-2025-08-07",
                "answer_markdown": "## Question\nQ\n\n## Citations\npaper-1 | Paper 1 | p.1",
                "selected_chunk_ids": [chunk.chunk_id for chunk in kwargs["selected_chunks"]],
                "supporting_chunk_ids": [chunk.chunk_id for chunk in kwargs["selected_chunks"]],
                "claim_count": len(kwargs["claims"]),
                "conflict_count": len(kwargs["conflict_groups"]),
                "citation_count": len(kwargs["selected_chunks"]),
                "answer_package": {
                    "query": kwargs["query"],
                    "short_answer": "Evidence favors a competitive mechanism, but the initial disagreement triggered follow-up retrieval.",
                    "evidence": [],
                    "conflicts": kwargs["conflict_groups"],
                    "synthesis": "## Question\nQ",
                    "citations": [],
                    "trace_summary": {},
                    "trace": [],
                },
            }

    result = run_query(
        embedded=embedded,
        embedder=QueryFakeEmbedder(),
        router=FakeRouter(),
        extractor=FakeExtractor(),
        conflict_classifier=FakeConflictClassifier(),
        synthesizer=FakeSynthesizer(),
        query="What is the mechanism of action of NVX-0228?",
        output_dir=output_dir,
        top_papers=2,
        top_chunks=2,
    )

    trace_payload = json.loads((output_dir / "trace.json").read_text(encoding="utf-8"))
    conflict_payload = json.loads((output_dir / "query_conflicts.json").read_text(encoding="utf-8"))
    claim_payload = json.loads((output_dir / "query_claims.json").read_text(encoding="utf-8"))

    assert top_chunk_calls["count"] == 2
    assert result["selection_policy"]["followup_chunks"] == ["paper-3::chunk-1"]
    assert result["conflict_summary"]["followup_triggered"] is True
    assert result["conflict_summary"]["followup_added_chunk_count"] == 1
    assert conflict_payload["conflicts"][0]["status"] == "methodological_variation"
    assert claim_payload["claim_count"] == 3
    assert "adaptive_retrieval_started" in result["trace_summary"]["steps"]
    assert "chunks_selected_followup" in result["trace_summary"]["steps"]
    assert trace_payload[6]["step"] == "adaptive_retrieval_started"
    assert trace_payload[7]["outputs"]["selected_chunk_ids"] == ["paper-3::chunk-1"]
