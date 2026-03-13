import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cli import run_pipeline
from config import AppConfig
from embeddings import OpenAIEmbedder, build_embedded_corpus
from schema import NormalizedChunk, PaperSummary


def test_app_config_loads_openai_defaults_from_env_file(tmp_path: Path):
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=test-key\n", encoding="utf-8")

    config = AppConfig.from_env(env_path)

    assert config.openai_api_key == "test-key"
    assert config.models.embedding == "text-embedding-3-small"
    assert config.models.generation == "gpt-5-mini-2025-08-07"
    assert config.models.claim_extraction == "gpt-5-mini-2025-08-07"
    assert config.embedding.batch_size == 64
    assert config.openai.max_parallel_requests == 8
    assert config.timeouts.router_seconds == 30
    assert config.timeouts.extraction_seconds == 45
    assert config.timeouts.conflict_seconds == 30
    assert config.timeouts.synthesis_seconds == 45


class FakeEmbeddingsAPI:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def create(self, *, model: str, input: list[str]):
        self.calls.append((model, list(input)))
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=[float(len(text)), float(index)])
                for index, text in enumerate(input)
            ]
        )


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.embeddings = FakeEmbeddingsAPI()


class ConcurrentEmbeddingsAPI:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.active_calls = 0
        self.max_active_calls = 0
        self._lock = threading.Lock()

    def create(self, *, model: str, input: list[str]):
        with self._lock:
            self.calls.append((model, list(input)))
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            time.sleep(0.05)
            return SimpleNamespace(
                data=[
                    SimpleNamespace(
                        index=index,
                        embedding=[float(sum(ord(char) for char in text)), float(len(text))],
                    )
                    for index, text in enumerate(input)
                ]
            )
        finally:
            with self._lock:
                self.active_calls -= 1


class ConcurrentFakeOpenAIClient:
    def __init__(self) -> None:
        self.embeddings = ConcurrentEmbeddingsAPI()


def test_embedded_corpus_builds_chunk_and_summary_matrices():
    chunks = [
        NormalizedChunk(
            paper_id="paper-1",
            paper_title="Paper 1",
            publication_date="2023-06-15",
            journal="Journal A",
            sample_size=10,
            chunk_id="chunk-1",
            chunk_type="text",
            section="Abstract",
            page=0,
            content="alpha",
            retrieval_text="alpha",
            paper_chunk_index=0,
        ),
        NormalizedChunk(
            paper_id="paper-1",
            paper_title="Paper 1",
            publication_date="2023-06-15",
            journal="Journal A",
            sample_size=10,
            chunk_id="chunk-2",
            chunk_type="table_row",
            section="Results",
            page=1,
            content="beta",
            retrieval_text="row beta",
            paper_chunk_index=1,
            source_chunk_id="table-1",
            table_row_index=0,
        ),
    ]
    summaries = [
        PaperSummary(
            summary_id="paper-1::summary",
            paper_id="paper-1",
            paper_title="Paper 1",
            publication_date="2023-06-15",
            journal="Journal A",
            sample_size=10,
            summary_text="Paper 1\nAbstract: alpha\nDiscussion: beta",
            source_chunk_ids=["chunk-1", "chunk-2"],
        )
    ]
    embedder = OpenAIEmbedder(
        client=FakeOpenAIClient(),
        model="text-embedding-3-small",
        batch_size=2,
    )

    embedded = build_embedded_corpus(chunks=chunks, paper_summaries=summaries, embedder=embedder)

    assert embedded.chunk_matrix.shape == (2, 2)
    assert embedded.paper_summary_matrix.shape == (1, 2)
    assert embedded.chunk_ids == ["chunk-1", "chunk-2"]
    assert embedded.paper_summary_ids == ["paper-1::summary"]
    assert np.allclose(embedded.chunk_matrix[0], np.array([5.0, 0.0], dtype=np.float32))
    assert embedded.chunk_index is not None
    assert embedded.paper_summary_index is not None
    assert embedded.chunk_index.ntotal == 2
    assert embedded.paper_summary_index.ntotal == 1


def test_embed_texts_parallelizes_batch_requests_and_preserves_order():
    client = ConcurrentFakeOpenAIClient()
    embedder = OpenAIEmbedder(
        client=client,
        model="text-embedding-3-small",
        batch_size=1,
        max_parallel_requests=4,
    )

    matrix = embedder.embed_texts(["alpha", "beta", "gamma", "delta"])

    assert client.embeddings.max_active_calls > 1
    assert np.allclose(
        matrix,
        np.asarray(
            [
                [518.0, 5.0],
                [412.0, 4.0],
                [515.0, 5.0],
                [522.0, 5.0],
            ],
            dtype=np.float32,
        ),
    )


def test_embedded_corpus_builds_faiss_indexes_with_cosine_search():
    chunks = [
        NormalizedChunk(
            paper_id="paper-1",
            paper_title="Paper 1",
            publication_date="2023-06-15",
            journal="Journal A",
            sample_size=10,
            chunk_id="chunk-1",
            chunk_type="text",
            section="Abstract",
            page=0,
            content="alpha",
            retrieval_text="alpha",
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
            page=1,
            content="alphabet",
            retrieval_text="alphabet",
            paper_chunk_index=1,
        ),
    ]
    summaries = [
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
    ]
    embedder = OpenAIEmbedder(
        client=FakeOpenAIClient(),
        model="text-embedding-3-small",
        batch_size=2,
    )

    embedded = build_embedded_corpus(chunks=chunks, paper_summaries=summaries, embedder=embedder)
    query = np.asarray([[5.0, 0.0]], dtype=np.float32)

    distances, indices = embedded.chunk_index.search(query, 2)

    assert indices.shape == (1, 2)
    assert int(indices[0][0]) == 0
    assert distances[0][0] > distances[0][1]


def test_run_pipeline_reuses_existing_artifacts_without_reembedding(tmp_path: Path):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir = tmp_path / "outputs"
    first_embedder = OpenAIEmbedder(
        client=FakeOpenAIClient(),
        model="text-embedding-3-small",
        batch_size=8,
    )

    initial_manifest = run_pipeline(
        data_dir=data_dir,
        output_dir=output_dir,
        embedder=first_embedder,
        embedding_model="text-embedding-3-small",
    )

    class ExplodingEmbedder:
        model = "text-embedding-3-small"

        def embed_texts(self, texts):
            raise AssertionError("cached artifact reuse should skip re-embedding")

    cached_manifest = run_pipeline(
        data_dir=data_dir,
        output_dir=output_dir,
        embedder=ExplodingEmbedder(),
        embedding_model="text-embedding-3-small",
    )

    assert cached_manifest["chunk_count"] == initial_manifest["chunk_count"]
    assert cached_manifest["paper_summary_count"] == initial_manifest["paper_summary_count"]
