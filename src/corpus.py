from __future__ import annotations

import json
from pathlib import Path

from schema import EmbeddedCorpus, GroundingBox, NormalizedChunk, PaperSummary


def load_normalized_corpus(data_dir: str | Path) -> EmbeddedCorpus:
    data_path = Path(data_dir)
    paper_paths = sorted(data_path.glob("*.json"))
    chunks: list[NormalizedChunk] = []
    summaries: list[PaperSummary] = []
    seen_paper_ids: set[str] = set()

    for paper_path in paper_paths:
        paper = json.loads(paper_path.read_text(encoding="utf-8"))
        if not _is_paper_payload(paper):
            continue
        metadata = paper["metadata"]
        paper_id = _paper_id_for(paper_path, metadata)
        if paper_id in seen_paper_ids:
            raise ValueError(f"Duplicate paper_id derived for corpus: {paper_id}")
        seen_paper_ids.add(paper_id)

        paper_chunks: list[NormalizedChunk] = []
        for index, chunk in enumerate(paper["chunks"]):
            normalized_chunk = _normalize_chunk(
                paper_id=paper_id,
                metadata=metadata,
                chunk=chunk,
                paper_chunk_index=index,
            )
            paper_chunks.append(normalized_chunk)
            chunks.append(normalized_chunk)
            chunks.extend(_table_row_pseudo_chunks(normalized_chunk))

        summaries.append(_build_paper_summary(paper_id=paper_id, metadata=metadata, chunks=paper_chunks))

    return EmbeddedCorpus(chunks=chunks, paper_summaries=summaries)


def _normalize_chunk(
    *,
    paper_id: str,
    metadata: dict,
    chunk: dict,
    paper_chunk_index: int,
) -> NormalizedChunk:
    chunk_id = _canonical_chunk_id(paper_id, paper_chunk_index)
    grounding = chunk.get("grounding")
    grounding_box = None
    if grounding and grounding.get("box"):
        grounding_box = GroundingBox(**grounding["box"])

    return NormalizedChunk(
        paper_id=paper_id,
        paper_title=metadata["title"],
        publication_date=metadata["publication_date"],
        journal=metadata["journal"],
        sample_size=metadata.get("sample_size"),
        chunk_id=chunk_id,
        chunk_type=chunk["type"],
        section=chunk["section"],
        page=chunk["page"],
        content=chunk["content"],
        retrieval_text=chunk["content"],
        grounding_box=grounding_box,
        paper_chunk_index=paper_chunk_index,
    )


def _table_row_pseudo_chunks(table_chunk: NormalizedChunk) -> list[NormalizedChunk]:
    if table_chunk.chunk_type != "table":
        return []

    title, header, rows = _parse_table(table_chunk.content)
    if not header or not rows:
        return []

    pseudo_chunks: list[NormalizedChunk] = []
    for row_index, row in enumerate(rows):
        retrieval_text = "\n".join(
            [
                title,
                f"Columns: {header}",
                f"Row: {row}",
            ]
        )
        pseudo_chunks.append(
            NormalizedChunk(
                paper_id=table_chunk.paper_id,
                paper_title=table_chunk.paper_title,
                publication_date=table_chunk.publication_date,
                journal=table_chunk.journal,
                sample_size=table_chunk.sample_size,
                chunk_id=f"{table_chunk.chunk_id}::row-{row_index}",
                chunk_type="table_row",
                section=table_chunk.section,
                page=table_chunk.page,
                content=row,
                retrieval_text=retrieval_text,
                grounding_box=table_chunk.grounding_box,
                paper_chunk_index=table_chunk.paper_chunk_index,
                source_chunk_id=table_chunk.chunk_id,
                table_row_index=row_index,
            )
        )
    return pseudo_chunks


def _parse_table(table_text: str) -> tuple[str, str, list[str]]:
    lines = [line.strip() for line in table_text.splitlines() if line.strip()]
    if not lines:
        return "", "", []

    title = lines[0]
    header_index = next((index for index, line in enumerate(lines[1:], start=1) if "|" in line), None)
    if header_index is None:
        return title, "", []

    header = lines[header_index]
    rows: list[str] = []
    for line in lines[header_index + 1 :]:
        if "|" not in line:
            break
        rows.append(line)
    return title, header, rows


def _build_paper_summary(*, paper_id: str, metadata: dict, chunks: list[NormalizedChunk]) -> PaperSummary:
    summary_parts = [metadata["title"]]
    source_chunk_ids: list[str] = []
    selected_any = False

    for label, prefix in [
        ("Abstract", "abstract"),
        ("Results", "results"),
        ("Discussion", "discussion"),
        ("Conclusion", "conclusion"),
    ]:
        section_chunks = [chunk for chunk in chunks if _normalized_section(chunk.section).startswith(prefix)]
        if not section_chunks:
            continue
        selected_any = True
        summary_parts.append(f"{label}:\n" + "\n\n".join(chunk.content for chunk in section_chunks))
        source_chunk_ids.extend(chunk.chunk_id for chunk in section_chunks)

    if not selected_any:
        fallback_chunks = [chunk for chunk in chunks if chunk.chunk_type == "text"][:2]
        if fallback_chunks:
            summary_parts.append(
                "Key excerpts:\n" + "\n\n".join(chunk.content for chunk in fallback_chunks)
            )
            source_chunk_ids.extend(chunk.chunk_id for chunk in fallback_chunks)

    summary_text = "\n\n".join(summary_parts)

    return PaperSummary(
        summary_id=f"{paper_id}::summary",
        paper_id=paper_id,
        paper_title=metadata["title"],
        publication_date=metadata["publication_date"],
        journal=metadata["journal"],
        sample_size=metadata.get("sample_size"),
        summary_text=summary_text,
        source_chunk_ids=source_chunk_ids,
    )


def _canonical_chunk_id(paper_id: str, paper_chunk_index: int) -> str:
    return f"{paper_id}::chunk-{paper_chunk_index + 1}"


def _is_paper_payload(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    return isinstance(payload.get("metadata"), dict) and isinstance(payload.get("chunks"), list)


def _paper_id_for(paper_path: Path, metadata: dict) -> str:
    metadata_filename = metadata.get("filename")
    if isinstance(metadata_filename, str) and metadata_filename.strip():
        return Path(metadata_filename).stem
    return paper_path.stem


def _normalized_section(section: str) -> str:
    return section.strip().lower()
