from __future__ import annotations

import re


NCT_ID_PATTERN = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)


def extract_nct_ids(text: str | None) -> list[str]:
    if not text:
        return []
    return sorted({match.upper() for match in NCT_ID_PATTERN.findall(text)})


def normalize_nct_ids(*texts: str | None) -> list[str]:
    ids: set[str] = set()
    for text in texts:
        ids.update(extract_nct_ids(text))
    return sorted(ids)


def claim_id_for(chunk_id: str, ordinal: int) -> str:
    return f"{chunk_id}::claim-{ordinal + 1}"
