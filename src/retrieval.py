from __future__ import annotations

import re
from typing import Iterable, Sequence

import faiss
import numpy as np


DENSE_WEIGHT = 0.65
LEXICAL_WEIGHT = 0.25
SECTION_WEIGHT = 0.10
FOCUS_WEIGHT = 0.15
TARGET_PENALTY_WEIGHT = 0.20
PAPER_DENSE_WEIGHT = 0.75
PAPER_LEXICAL_WEIGHT = 0.25

SECTION_PRIORS = {
    "discussion": 1.0,
    "results": 1.0,
    "abstract": 0.8,
    "conclusion": 0.9,
    "introduction": 0.4,
    "methods": 0.3,
}
DEFAULT_SECTION_PRIOR = 0.5

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "with",
}

NCT_ID_PATTERN = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
HYPHENATED_ENTITY_PATTERN = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")
ALPHANUMERIC_ENTITY_PATTERN = re.compile(r"\b[A-Z]{2,}\d{2,}[A-Z0-9]*\b")
UPPERCASE_TARGET_PATTERN = re.compile(r"\b[A-Z]{3,}\d[A-Z0-9]*\b")


def rank_papers(
    *,
    queries: Sequence[str],
    query_vectors: np.ndarray,
    embedded,
    top_papers: int,
) -> list[dict[str, object]]:
    dense_scores = np.clip(
        max_dense_similarity(
            query_vectors,
            matrix=embedded.paper_summary_matrix,
            index=embedded.paper_summary_index,
        ),
        0.0,
        1.0,
    )
    lexical_scores = np.asarray(
        [
            max(lexical_overlap_score(query, summary.summary_text) for query in queries)
            for summary in embedded.paper_summaries
        ],
        dtype=np.float32,
    )
    final_scores = PAPER_DENSE_WEIGHT * dense_scores + PAPER_LEXICAL_WEIGHT * lexical_scores
    ranked_papers = np.argsort(final_scores)[::-1][:top_papers]
    results: list[dict[str, object]] = []
    for index in ranked_papers:
        summary = embedded.paper_summaries[int(index)]
        results.append(
            {
                "paper_id": summary.paper_id,
                "summary_id": summary.summary_id,
                "paper_title": summary.paper_title,
                "dense_score": float(dense_scores[int(index)]),
                "lexical_score": float(lexical_scores[int(index)]),
                "final_score": float(final_scores[int(index)]),
                "score": float(final_scores[int(index)]),
            }
        )
    return results


def rank_chunks(
    *,
    queries: Sequence[str],
    query_vectors: np.ndarray,
    embedded,
    selected_paper_ids: set[str],
    top_chunks: int,
    preferred_sections: Sequence[str] | None = None,
    must_have_properties: Sequence[str] | None = None,
    focus_entities: Sequence[str] | None = None,
    disallowed_targets: Sequence[str] | None = None,
) -> list[dict[str, object]]:
    scored_chunks = score_chunks(
        queries=queries,
        query_vectors=query_vectors,
        embedded=embedded,
        selected_paper_ids=selected_paper_ids,
        preferred_sections=preferred_sections,
        must_have_properties=must_have_properties,
        focus_entities=focus_entities,
        disallowed_targets=disallowed_targets,
    )
    return scored_chunks[:top_chunks]


def hierarchical_select_chunks(
    *,
    queries: Sequence[str],
    query_vectors: np.ndarray,
    embedded,
    top_paper_results: Sequence[dict[str, object]],
    top_chunks: int,
    max_chunks_per_paper: int = 2,
    min_distinct_papers: int = 3,
    preferred_sections: Sequence[str] | None = None,
    must_have_properties: Sequence[str] | None = None,
    focus_entities: Sequence[str] | None = None,
    disallowed_targets: Sequence[str] | None = None,
) -> list[dict[str, object]]:
    selected_paper_ids = [item["paper_id"] for item in top_paper_results]
    scored_chunks = score_chunks(
        queries=queries,
        query_vectors=query_vectors,
        embedded=embedded,
        selected_paper_ids=set(selected_paper_ids),
        preferred_sections=preferred_sections,
        must_have_properties=must_have_properties,
        focus_entities=focus_entities,
        disallowed_targets=disallowed_targets,
    )
    by_paper: dict[str, list[dict[str, object]]] = {}
    for chunk in scored_chunks:
        by_paper.setdefault(chunk["paper_id"], []).append(chunk)

    selected: list[dict[str, object]] = []
    selected_ids: set[str] = set()
    paper_counts: dict[str, int] = {}

    # Ensure at least one chunk from the first N ranked papers when available.
    for paper_id in selected_paper_ids[:min_distinct_papers]:
        paper_chunks = by_paper.get(paper_id, [])
        if not paper_chunks:
            continue
        chosen = paper_chunks[0]
        selected.append(chosen)
        selected_ids.add(chosen["chunk_id"])
        paper_counts[paper_id] = 1

    # Fill the remaining budget globally while respecting the per-paper cap.
    for chunk in scored_chunks:
        paper_id = chunk["paper_id"]
        if len(selected) >= top_chunks:
            break
        if chunk["chunk_id"] in selected_ids:
            continue
        if paper_id not in set(selected_paper_ids):
            continue
        if paper_counts.get(paper_id, 0) >= max_chunks_per_paper:
            continue
        selected.append(chunk)
        selected_ids.add(chunk["chunk_id"])
        paper_counts[paper_id] = paper_counts.get(paper_id, 0) + 1

    selected.sort(key=lambda item: item["final_score"], reverse=True)
    return selected


def score_chunks(
    *,
    queries: Sequence[str],
    query_vectors: np.ndarray,
    embedded,
    selected_paper_ids: set[str],
    preferred_sections: Sequence[str] | None = None,
    must_have_properties: Sequence[str] | None = None,
    focus_entities: Sequence[str] | None = None,
    disallowed_targets: Sequence[str] | None = None,
) -> list[dict[str, object]]:
    candidate_indices = [
        index
        for index, chunk in enumerate(embedded.chunks)
        if chunk.paper_id in selected_paper_ids
    ]
    if not candidate_indices:
        return []

    all_dense_scores = np.clip(
        max_dense_similarity(
            query_vectors,
            matrix=embedded.chunk_matrix,
            index=embedded.chunk_index,
        ),
        0.0,
        1.0,
    )

    ranked_chunks: list[dict[str, object]] = []
    for position, chunk_index in enumerate(candidate_indices):
        chunk = embedded.chunks[chunk_index]
        dense_score = float(all_dense_scores[chunk_index])
        lexical_score = max(
            lexical_overlap_score(query, chunk.retrieval_text or chunk.content)
            for query in queries
        )
        focus_score = property_focus_score(
            must_have_properties,
            chunk.retrieval_text or chunk.content,
        )
        entity_focus = entity_focus_score(
            focus_entities,
            chunk.retrieval_text or chunk.content,
        )
        combined_focus_score = max(focus_score, entity_focus)
        target_penalty = disallowed_target_penalty(
            disallowed_targets,
            chunk.retrieval_text or chunk.content,
        )
        section_prior_score = section_prior_for(
            chunk.section,
            preferred_sections=preferred_sections,
        )
        final_score = (
            0.55 * dense_score
            + 0.20 * lexical_score
            + SECTION_WEIGHT * section_prior_score
            + FOCUS_WEIGHT * combined_focus_score
            - TARGET_PENALTY_WEIGHT * target_penalty
        )
        ranked_chunks.append(
            {
                "chunk_id": chunk.chunk_id,
                "paper_id": chunk.paper_id,
                "paper_title": chunk.paper_title,
                "section": chunk.section,
                "page": chunk.page,
                "chunk_type": chunk.chunk_type,
                "dense_score": dense_score,
                "lexical_score": lexical_score,
                "focus_score": combined_focus_score,
                "property_focus_score": focus_score,
                "entity_focus_score": entity_focus,
                "target_penalty": target_penalty,
                "section_prior_score": section_prior_score,
                "final_score": final_score,
                "match_explanations": build_match_explanations(
                    focus_entities=focus_entities,
                    disallowed_targets=disallowed_targets,
                    document=chunk.retrieval_text or chunk.content,
                ),
                "content_preview": chunk.content[:300],
            }
        )

    ranked_chunks.sort(
        key=lambda item: (item["focus_score"] > 0.0, item["focus_score"], item["final_score"]),
        reverse=True,
    )
    return ranked_chunks


def lexical_overlap_score(query: str, document: str) -> float:
    query_tokens = set(tokenize_for_lexical(query))
    if not query_tokens:
        return 0.0

    document_tokens = set(tokenize_for_lexical(document))
    if not document_tokens:
        return 0.0

    overlap = query_tokens & document_tokens
    return len(overlap) / min(len(query_tokens), len(document_tokens))


def build_retrieval_queries(
    *,
    query: str,
    follow_up_terms: Sequence[str],
    must_have_properties: Sequence[str],
) -> list[str]:
    queries: list[str] = []
    compound = extract_primary_entity(query)
    compound_signature = normalize_entity_signature(compound) if compound else None

    def add(item: str) -> None:
        candidate = " ".join(item.split())
        if candidate and candidate not in queries:
            queries.append(candidate)

    add(query)
    for property_name in must_have_properties:
        if compound:
            add(f"{compound} {property_name}")
        else:
            add(property_name)
    for term in follow_up_terms:
        normalized_term = term.strip()
        if compound and normalized_term.lower() == compound.lower():
            continue
        if compound and compound_signature and term_contains_entity(normalized_term, compound_signature):
            add(normalized_term)
        elif compound:
            add(f"{compound} {term}")
        else:
            add(term)
    return queries


def section_prior_for(section: str, preferred_sections: Sequence[str] | None = None) -> float:
    normalized = section.strip().lower()
    preferred_score = preferred_section_score(normalized, preferred_sections)
    if preferred_score is not None:
        base_score = DEFAULT_SECTION_PRIOR
        for prefix, score in SECTION_PRIORS.items():
            if normalized.startswith(prefix):
                base_score = score
                break
        return max(base_score, preferred_score)
    for prefix, score in SECTION_PRIORS.items():
        if normalized.startswith(prefix):
            return score
    return DEFAULT_SECTION_PRIOR


def preferred_section_score(
    normalized_section: str,
    preferred_sections: Sequence[str] | None,
) -> float | None:
    if not preferred_sections:
        return None
    for index, preferred_section in enumerate(preferred_sections):
        preferred_prefix = preferred_section.strip().lower()
        if preferred_prefix and normalized_section.startswith(preferred_prefix):
            return max(1.0 - 0.1 * index, 0.7)
    return None


def property_focus_score(
    must_have_properties: Sequence[str] | None,
    document: str,
) -> float:
    if not must_have_properties:
        return 0.0
    return max(
        lexical_overlap_score(property_name, document)
        for property_name in must_have_properties
    )


def entity_focus_score(
    focus_entities: Sequence[str] | None,
    document: str,
) -> float:
    if not focus_entities:
        return 0.0
    return max(
        lexical_overlap_score(entity, document)
        for entity in focus_entities
    )


def disallowed_target_penalty(
    disallowed_targets: Sequence[str] | None,
    document: str,
) -> float:
    if not disallowed_targets:
        return 0.0
    return max(
        lexical_overlap_score(target, document)
        for target in disallowed_targets
    )


def build_match_explanations(
    *,
    focus_entities: Sequence[str] | None,
    disallowed_targets: Sequence[str] | None,
    document: str,
) -> list[str]:
    explanations: list[str] = []
    for entity in focus_entities or []:
        score = lexical_overlap_score(entity, document)
        if score > 0.0:
            explanations.append(f"focus:{entity}")
    for target in disallowed_targets or []:
        score = lexical_overlap_score(target, document)
        if score > 0.0:
            explanations.append(f"penalty:{target}")
    return explanations


def tokenize_for_lexical(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def extract_primary_entity(query: str) -> str | None:
    nct_match = NCT_ID_PATTERN.search(query)
    if nct_match:
        return nct_match.group(0).upper()

    for pattern in (
        HYPHENATED_ENTITY_PATTERN,
        ALPHANUMERIC_ENTITY_PATTERN,
        UPPERCASE_TARGET_PATTERN,
    ):
        match = _first_valid_entity_match(query, pattern)
        if match is not None:
            return match
    return None


def _first_valid_entity_match(text: str, pattern: re.Pattern[str]) -> str | None:
    for match in pattern.finditer(text):
        candidate = match.group(0)
        if len(candidate) < 4:
            continue
        if candidate.lower() in STOPWORDS:
            continue
        return candidate
    return None


def normalize_entity_signature(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def term_contains_entity(term: str, entity_signature: str) -> bool:
    return entity_signature != "" and entity_signature in normalize_entity_signature(term)


def cosine_similarity(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.empty((0,), dtype=np.float32)

    query_norm = np.linalg.norm(query_vector)
    matrix_norms = np.linalg.norm(matrix, axis=1)
    denominator = matrix_norms * query_norm
    denominator = np.where(denominator == 0.0, 1e-12, denominator)
    return (matrix @ query_vector) / denominator


def max_cosine_similarity(query_vectors: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.empty((0,), dtype=np.float32)
    if query_vectors.ndim == 1:
        return cosine_similarity(query_vectors, matrix)

    scores = [cosine_similarity(query_vector, matrix) for query_vector in query_vectors]
    return np.max(np.vstack(scores), axis=0)


def max_dense_similarity(
    query_vectors: np.ndarray,
    *,
    matrix: np.ndarray | None,
    index,
) -> np.ndarray:
    if index is not None:
        return max_faiss_similarity(query_vectors, index=index)
    if matrix is None:
        return np.empty((0,), dtype=np.float32)
    return max_cosine_similarity(query_vectors, matrix)


def max_faiss_similarity(query_vectors: np.ndarray, *, index) -> np.ndarray:
    if index is None or index.ntotal == 0:
        return np.empty((0,), dtype=np.float32)

    normalized_queries = np.asarray(query_vectors, dtype=np.float32)
    if normalized_queries.ndim == 1:
        normalized_queries = normalized_queries.reshape(1, -1)
    normalized_queries = normalized_queries.copy()
    faiss.normalize_L2(normalized_queries)

    distances, indices = index.search(normalized_queries, index.ntotal)
    max_scores = np.full((index.ntotal,), -1.0, dtype=np.float32)
    for row_distances, row_indices in zip(distances, indices):
        for distance, item_index in zip(row_distances, row_indices):
            if item_index < 0:
                continue
            max_scores[item_index] = max(max_scores[item_index], distance)
    return max_scores
