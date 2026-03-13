from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable, Sequence

import faiss
import numpy as np
from openai import OpenAI

from config import AppConfig
from schema import EmbeddedCorpus, NormalizedChunk, PaperSummary


class OpenAIEmbedder:
    def __init__(
        self,
        *,
        client: OpenAI,
        model: str,
        batch_size: int = 64,
        max_parallel_requests: int = 8,
    ) -> None:
        self.client = client
        self.model = model
        self.batch_size = batch_size
        self.max_parallel_requests = max_parallel_requests

    @classmethod
    def from_config(cls, config: AppConfig) -> "OpenAIEmbedder":
        client = OpenAI(api_key=config.openai_api_key)
        return cls(
            client=client,
            model=config.models.embedding,
            batch_size=config.embedding.batch_size,
            max_parallel_requests=config.openai.max_parallel_requests,
        )

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        batches = [
            (batch_start, list(texts[batch_start : batch_start + self.batch_size]))
            for batch_start in range(0, len(texts), self.batch_size)
        ]
        if len(batches) == 1 or self.max_parallel_requests == 1:
            rows = []
            for _, batch in batches:
                rows.extend(self._embed_batch(batch))
            return np.asarray(rows, dtype=np.float32)

        rows_by_batch_start: dict[int, list[list[float]]] = {}
        max_workers = min(self.max_parallel_requests, len(batches))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._embed_batch, batch): batch_start
                for batch_start, batch in batches
            }
            for future in as_completed(futures):
                batch_start = futures[future]
                rows_by_batch_start[batch_start] = future.result()

        rows: list[list[float]] = []
        for batch_start, _ in batches:
            rows.extend(rows_by_batch_start[batch_start])
        return np.asarray(rows, dtype=np.float32)

    def _embed_batch(self, batch: Sequence[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=list(batch))
        ordered = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in ordered]


def build_embedded_corpus(
    *,
    chunks: Sequence[NormalizedChunk],
    paper_summaries: Sequence[PaperSummary],
    embedder: OpenAIEmbedder,
) -> EmbeddedCorpus:
    chunk_texts = [chunk.retrieval_text or chunk.content for chunk in chunks]
    summary_texts = [summary.summary_text for summary in paper_summaries]

    chunk_matrix = embedder.embed_texts(chunk_texts)
    paper_summary_matrix = embedder.embed_texts(summary_texts)

    return EmbeddedCorpus(
        chunks=list(chunks),
        paper_summaries=list(paper_summaries),
        chunk_ids=[chunk.chunk_id for chunk in chunks],
        paper_summary_ids=[summary.summary_id for summary in paper_summaries],
        chunk_matrix=chunk_matrix,
        paper_summary_matrix=paper_summary_matrix,
        chunk_index=build_faiss_index(chunk_matrix),
        paper_summary_index=build_faiss_index(paper_summary_matrix),
    )


def build_faiss_index(matrix: np.ndarray):
    if matrix.size == 0:
        return None

    normalized = normalize_embeddings(matrix)
    index = faiss.IndexFlatIP(normalized.shape[1])
    index.add(normalized)
    return index


def normalize_embeddings(matrix: np.ndarray) -> np.ndarray:
    normalized = np.asarray(matrix, dtype=np.float32).copy()
    if normalized.size == 0:
        return normalized
    faiss.normalize_L2(normalized)
    return normalized
